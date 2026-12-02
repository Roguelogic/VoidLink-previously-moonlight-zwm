// Copyright (c) 2026 Hans-Kristian Arntzen
// SPDX-License-Identifier: MIT

// Metal backend for the PyroWave decoder. Mirrors the compute path of
// pyrowave_decoder.cpp; the fragment iDWT path is not ported. The device object
// and the wavelet pyramid it shares with the encoder live in
// pyrowave_common.mm.

#include "pyrowave_common.hpp"

#include <algorithm>
#include <memory>
#include <string.h>
#include <vector>

using namespace PyroWave;

namespace
{
struct DequantBandDesc
{
	int32_t block_offset_32x32;
	int32_t block_stride_32x32;
	uint32_t component;
	uint32_t output_layer;
};
static_assert(sizeof(DequantBandDesc) == 16, "DequantBandDesc layout mismatch.");

struct DequantPush
{
	int32_t resolution[2];
	uint32_t band_desc_offset;
	uint32_t force_zero_clear;
};
static_assert(sizeof(DequantPush) == 16, "DequantPush layout mismatch.");

struct IdwtPush
{
	int32_t resolution[2];
	float inv_resolution[2];
};
static_assert(sizeof(IdwtPush) == 16, "IdwtPush layout mismatch.");

// How many decodes a caller may have in flight before acquiring a slot waits for the
// oldest. 4 slots cover 120-240 Hz in-flight GPU decode command buffers without stalling
// while reducing shared upload RAM by 60%.
constexpr size_t UploadSlotCount = 4;
constexpr size_t BaselineUploadPayloadBytes = 512 * 1024;

struct UploadSlot
{
	id<MTLBuffer> offsets;
	id<MTLBuffer> payload;
	id<MTLCommandBuffer> consumer;

	void reclaim()
	{
		if (!consumer)
			return;
		// Returns immediately unless the caller really is UploadSlotCount ahead.
		[consumer waitUntilCompleted];
		consumer = nil;
	}

	// No destructor: ARC releases both buffers, and Metal keeps anything a command
	// buffer still references alive on its own.
};
}

struct pyrowave_decoder_opaque
{
	pyrowave_device device = nullptr;

	BlockLayout layout;
	BitstreamParser parser;
	WaveletPyramid wavelet;

	// Fixed size on purpose: a vector that appended whenever no slot was free grew
	// without bound when a caller submitted faster than the GPU drained.
	UploadSlot upload_slots[UploadSlotCount];
	size_t next_upload_slot = 0;
	id<MTLBuffer> zero_state_buffer;
	id<MTLBuffer> dequant_band_descs;
	uint32_t dequant_level_desc_offset[DecompositionLevels] = {};
	uint32_t dequant_level_band_count[DecompositionLevels] = {};
	bool force_zero_clear = true;
	bool parser_dirty = false;
};

namespace
{
// Overallocates so that a steadily sized stream stops reallocating.
bool ensure_buffer(pyrowave_device device, __strong id<MTLBuffer> *buffer, size_t size)
{
	if (*buffer && (*buffer).length >= size)
		return true;

	size_t allocate = size <= (SIZE_MAX - size / 2) ? (size + size / 2) : size;
	if (allocate < 64 * 1024)
		allocate = 64 * 1024;

	*buffer = [device->mtl newBufferWithLength:allocate options:MTLResourceStorageModeShared];
	if (!*buffer)
	{
		device->log("Failed to allocate a %zu byte upload buffer.", allocate);
		return false;
	}

	return true;
}

UploadSlot *acquire_upload_slot(pyrowave_decoder decoder, size_t offsets_size, size_t payload_size)
{
	UploadSlot *slot = &decoder->upload_slots[decoder->next_upload_slot];
	decoder->next_upload_slot = (decoder->next_upload_slot + 1) % UploadSlotCount;

	// Applies back pressure rather than allocating another slot.
	slot->reclaim();

	if (!ensure_buffer(decoder->device, &slot->offsets, offsets_size) ||
	    !ensure_buffer(decoder->device, &slot->payload, payload_size))
		return nullptr;

	return slot;
}

void encode_dequant(pyrowave_decoder decoder, id<MTLComputeCommandEncoder> enc, UploadSlot *slot)
{
	auto &layout = decoder->layout;
	const bool chroma_420 = layout.chroma == ChromaSubsampling::Chroma420;

	[enc setComputePipelineState:decoder->device->dequant_pipeline];
	// The u8/u16/u32 aliases of the payload collapse into a single binding in MSL.
	[enc setBuffer:slot->payload offset:0 atIndex:0];
	[enc setBuffer:slot->offsets offset:0 atIndex:2];
	[enc setBuffer:decoder->zero_state_buffer offset:0 atIndex:3];
	[enc setBuffer:decoder->dequant_band_descs offset:0 atIndex:4];

	for (int level = 0; level < DecompositionLevels; level++)
	{
		const int w = layout.level_width(level);
		const int h = layout.level_height(level);
		id<MTLTexture> texs[3] = {
			decoder->wavelet.component_layer_views[0][level],
			(chroma_420 && level == 0) ? decoder->wavelet.component_layer_views[0][0] : decoder->wavelet.component_layer_views[1][level],
			(chroma_420 && level == 0) ? decoder->wavelet.component_layer_views[0][0] : decoder->wavelet.component_layer_views[2][level],
		};
		[enc setTextures:texs withRange:NSMakeRange(0, 3)];

		DequantPush push = {};
		push.resolution[0] = w;
		push.resolution[1] = h;
		push.band_desc_offset = decoder->dequant_level_desc_offset[level];
		push.force_zero_clear = decoder->force_zero_clear ? 1u : 0u;
		[enc setBytes:&push length:sizeof(push) atIndex:1];

		[enc dispatchThreadgroups:MTLSizeMake((w + 31) / 32,
		                                     (h + 31) / 32,
		                                     decoder->dequant_level_band_count[level])
		      threadsPerThreadgroup:MTLSizeMake(DequantThreadgroupSize, 1, 1)];
	}
}

void encode_idwt_dispatch(pyrowave_decoder decoder, id<MTLComputeCommandEncoder> enc,
                          const IdwtPush &push, id<MTLTexture> const inputs[3],
                          id<MTLTexture> const outputs[3], uint32_t component_count,
                          bool dc_shift)
{
	[enc setComputePipelineState:decoder->device->idwt_pipeline[dc_shift ? 1 : 0]];
	[enc setBytes:&push length:sizeof(push) atIndex:0];
	id<MTLTexture> tex_bindings[6] = {
		inputs[0],
		component_count > 1 ? inputs[1] : inputs[0],
		component_count > 2 ? inputs[2] : inputs[0],
		outputs[0],
		component_count > 1 ? outputs[1] : outputs[0],
		component_count > 2 ? outputs[2] : outputs[0],
	};
	[enc setTextures:tex_bindings withRange:NSMakeRange(0, 6)];
	[enc setSamplerState:decoder->device->mirror_repeat_sampler atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake((push.resolution[0] + 15) / 16,
	                                     (push.resolution[1] + 15) / 16,
	                                     component_count)
	      threadsPerThreadgroup:MTLSizeMake(IdwtThreadgroupSize, 1, 1)];
}

void encode_idwt(pyrowave_decoder decoder, id<MTLComputeCommandEncoder> enc,
                 id<MTLTexture> const planes[3])
{
	auto &layout = decoder->layout;
	const bool chroma_420 = layout.chroma == ChromaSubsampling::Chroma420;

	for (int input_level = DecompositionLevels - 1; input_level >= 0; input_level--)
	{
		// Levels are a dependent chain: this one reads the LL band the previous
		// one produced. Within a level the three components are independent, so
		// we batch them via grid.z and barrier only at level boundaries.
		if (input_level != DecompositionLevels - 1)
			[enc memoryBarrierWithScope:MTLBarrierScopeTextures];

		IdwtPush push = {};
		// The shader transposes on load, so resolution is swapped here.
		push.resolution[0] = layout.level_height(input_level);
		push.resolution[1] = layout.level_width(input_level);
		push.inv_resolution[0] = 1.0f / float(push.resolution[0]);
		push.inv_resolution[1] = 1.0f / float(push.resolution[1]);

		if (input_level == 0)
		{
			// Final level writes the output planes directly. Under 420 the chroma
			// planes were already finished one level earlier.
			const uint32_t components = chroma_420 ? 1u : uint32_t(NumComponents);
			id<MTLTexture> inputs[3] = {
				decoder->wavelet.component_layer_views[0][0],
				chroma_420 ? decoder->wavelet.component_layer_views[0][0] : decoder->wavelet.component_layer_views[1][0],
				chroma_420 ? decoder->wavelet.component_layer_views[0][0] : decoder->wavelet.component_layer_views[2][0],
			};
			encode_idwt_dispatch(decoder, enc, push, inputs, planes, components, true);
		}
		else if (chroma_420 && input_level == 1)
		{
			id<MTLTexture> luma_in[3] = { decoder->wavelet.component_layer_views[0][1], nil, nil };
			id<MTLTexture> luma_out[3] = { decoder->wavelet.component_ll_views[0][0], nil, nil };
			encode_idwt_dispatch(decoder, enc, push, luma_in, luma_out, 1u, false);

			id<MTLTexture> chroma_in[3] = {
				decoder->wavelet.component_layer_views[1][1],
				decoder->wavelet.component_layer_views[2][1],
				nil,
			};
			id<MTLTexture> chroma_out[3] = { planes[1], planes[2], nil };
			encode_idwt_dispatch(decoder, enc, push, chroma_in, chroma_out, 2u, true);
		}
		else
		{
			id<MTLTexture> inputs[3] = {
				decoder->wavelet.component_layer_views[0][input_level],
				decoder->wavelet.component_layer_views[1][input_level],
				decoder->wavelet.component_layer_views[2][input_level],
			};
			id<MTLTexture> outputs[3] = {
				decoder->wavelet.component_ll_views[0][input_level - 1],
				decoder->wavelet.component_ll_views[1][input_level - 1],
				decoder->wavelet.component_ll_views[2][input_level - 1],
			};
			encode_idwt_dispatch(decoder, enc, push, inputs, outputs, uint32_t(NumComponents), false);
		}
	}
}

bool validate_plane(pyrowave_device device, id<MTLTexture> texture, int index, int width, int height)
{
	if (!texture)
	{
		device->log("Output plane %d is NULL.", index);
		return false;
	}

	if (texture.textureType != MTLTextureType2D)
	{
		device->log("Output plane %d must be MTLTextureType2D.", index);
		return false;
	}

	if (int(texture.width) != width || int(texture.height) != height)
	{
		device->log("Output plane %d is %ux%u, expected %dx%d.",
		            index, unsigned(texture.width), unsigned(texture.height), width, height);
		return false;
	}

	if ((texture.usage & MTLTextureUsageShaderWrite) == 0)
	{
		device->log("Output plane %d was not created with MTLTextureUsageShaderWrite.", index);
		return false;
	}

	return true;
}

bool validate_planes(pyrowave_decoder decoder, const pyrowave_gpu_buffers *buffers, __strong id<MTLTexture> *planes)
{
	auto &layout = decoder->layout;
	auto *device = decoder->device;
	const int chroma_width = layout.chroma == ChromaSubsampling::Chroma420 ?
	                         layout.width / 2 : layout.width;
	const int chroma_height = layout.chroma == ChromaSubsampling::Chroma420 ?
	                          layout.height / 2 : layout.height;

	for (int i = 0; i < 3; i++)
	{
		planes[i] = (__bridge id<MTLTexture>)(buffers->planes[i]);
		const int expected_width = i == 0 ? layout.width : chroma_width;
		const int expected_height = i == 0 ? layout.height : chroma_height;
		if (!validate_plane(device, planes[i], i, expected_width, expected_height))
			return false;
	}

	return true;
}

bool encode_decode_work(pyrowave_decoder decoder, id<MTLCommandBuffer> cmd, UploadSlot *slot, id<MTLTexture> const planes[3])
{
	auto *device = decoder->device;

	// Per pass timestamps, null unless collection is on. Timing the command buffer
	// as a whole would be meaningless: it is the caller's and may carry other work.
	auto batch = device->timestamps->begin_batch();

	if (!batch)
	{
		auto enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
		if (!enc)
			return false;

		enc.label = @("pyrowave decode");
		encode_dequant(decoder, enc, slot);
		[enc memoryBarrierWithScope:MTLBarrierScopeTextures];
		encode_idwt(decoder, enc, planes);
		[enc endEncoding];
	}
	else
	{
		// Every dequant dispatch writes a distinct (component, level, band) region of
		// the pyramid and none reads another's output, so they can all run at once.
		auto dequant_enc = begin_compute_pass(cmd, MTLDispatchTypeConcurrent, batch.get(), "decode dequant");
		if (!dequant_enc)
			return false;

		dequant_enc.label = @("pyrowave dequant");
		encode_dequant(decoder, dequant_enc, slot);
		[dequant_enc endEncoding];

		// The iDWT is a dependent chain across levels, with barriers at level boundaries only.
		auto idwt_enc = begin_compute_pass(cmd, MTLDispatchTypeConcurrent, batch.get(), "decode idwt");
		if (!idwt_enc)
			return false;

		idwt_enc.label = @("pyrowave idwt");
		encode_idwt(decoder, idwt_enc, planes);
		[idwt_enc endEncoding];

		batch->submit(cmd);
	}

	decoder->force_zero_clear = false;

	// Retained until this slot comes round again, so its buffers cannot be rewritten
	// while the GPU is still reading them.
	slot->consumer = cmd;
	return true;
}
}

//////
// Public API

pyrowave_result pyrowave_decoder_create(const pyrowave_decoder_create_info *info, pyrowave_decoder *decoder)
{
	if (!info || !decoder || !info->device)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (info->chroma != PYROWAVE_CHROMA_SUBSAMPLING_420 &&
	    info->chroma != PYROWAVE_CHROMA_SUBSAMPLING_444)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	const bool chroma_420 = info->chroma == PYROWAVE_CHROMA_SUBSAMPLING_420;
	if (chroma_420 && ((info->width & 1) != 0 || (info->height & 1) != 0))
	{
		info->device->log("420 subsampling requires even dimensions, got %dx%d.",
		                  info->width, info->height);
		return PYROWAVE_ERROR_INVALID_ARGUMENT;
	}

	auto created = std::unique_ptr<pyrowave_decoder_opaque>(new (std::nothrow) pyrowave_decoder_opaque);
	if (!created)
		return PYROWAVE_ERROR_OUT_OF_HOST_MEMORY;

	created->device = info->device;

	if (!created->layout.init(info->width, info->height,
	                          chroma_420 ? ChromaSubsampling::Chroma420 : ChromaSubsampling::Chroma444))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	created->parser.init(&created->layout);

	if (!created->wavelet.init(created->device, created->layout))
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;

	std::vector<DequantBandDesc> descs;
	descs.reserve(48);
	for (int level = 0; level < DecompositionLevels; level++)
	{
		created->dequant_level_desc_offset[level] = uint32_t(descs.size());
		for (int component = 0; component < NumComponents; component++)
		{
			if (level == 0 && component != 0 && chroma_420)
				continue;
			for (int band = (level == DecompositionLevels - 1 ? 0 : 1); band < 4; band++)
			{
				const auto &meta = created->layout.block_meta[component][level][band];
				DequantBandDesc desc = {};
				desc.block_offset_32x32 = meta.block_offset_32x32;
				desc.block_stride_32x32 = meta.block_stride_32x32;
				desc.component = uint32_t(component);
				desc.output_layer = uint32_t(band);
				descs.push_back(desc);
			}
		}
		created->dequant_level_band_count[level] =
				uint32_t(descs.size()) - created->dequant_level_desc_offset[level];
	}

	const size_t descs_size = std::max<size_t>(descs.size() * sizeof(DequantBandDesc), 16);
	created->dequant_band_descs =
			[created->device->mtl newBufferWithLength:descs_size options:MTLResourceStorageModeShared];
	if (!created->dequant_band_descs)
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;
	if (!descs.empty())
		memcpy(created->dequant_band_descs.contents, descs.data(), descs.size() * sizeof(DequantBandDesc));

	const size_t zero_state_size = std::max<size_t>(size_t(created->layout.block_count_32x32), 4);
	created->zero_state_buffer =
			[created->device->mtl newBufferWithLength:zero_state_size options:MTLResourceStorageModePrivate];
	if (!created->zero_state_buffer)
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;
	created->force_zero_clear = true;

	const size_t offsets_size = std::max<size_t>(size_t(created->layout.block_count_32x32) * sizeof(uint32_t), 4);
	for (size_t i = 0; i < UploadSlotCount; i++)
	{
		created->upload_slots[i].offsets =
				[created->device->mtl newBufferWithLength:offsets_size options:MTLResourceStorageModeShared];
		created->upload_slots[i].payload =
				[created->device->mtl newBufferWithLength:BaselineUploadPayloadBytes options:MTLResourceStorageModeShared];
		if (!created->upload_slots[i].offsets || !created->upload_slots[i].payload)
			return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;
	}

	*decoder = created.release();
	return PYROWAVE_SUCCESS;
}

void pyrowave_decoder_destroy(pyrowave_decoder decoder)
{
	delete decoder;
}

void pyrowave_decoder_clear(pyrowave_decoder decoder)
{
	if (!decoder)
		return;
	if (decoder->parser_dirty)
	{
		decoder->parser.clear();
		decoder->parser_dirty = false;
	}
	decoder->force_zero_clear = true;
}

void pyrowave_decoder_invalidate_zero_state(pyrowave_decoder decoder)
{
	if (!decoder)
		return;
	decoder->force_zero_clear = true;
}

pyrowave_result pyrowave_decoder_push_packet(pyrowave_decoder decoder, const void *data, size_t size)
{
	if (!decoder || (!data && size != 0))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	decoder->parser_dirty = true;
	if (!decoder->parser.push_packet(data, size))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	return PYROWAVE_SUCCESS;
}

bool pyrowave_decoder_decode_is_ready(pyrowave_decoder decoder, bool allow_partial_frame)
{
	return decoder && decoder->parser.decode_is_ready(allow_partial_frame);
}

bool pyrowave_decoder_decode_is_ready_with_sideband(pyrowave_decoder decoder, bool allow_partial_frame,
                                                    int num_pristine_bands, float minimum_packet_ratio,
                                                    const uint32_t *active_block_mask, size_t word_count)
{
	// num_pristine_bands is range checked only by an assert in has_pristine_bands(),
	// matching the Vulkan C API. It indexes block_meta[..][DecompositionLevels - band][..],
	// so a large enough value walks off the front of the array with NDEBUG.
	if (!decoder)
		return false;

	return decoder->parser.decode_is_ready(allow_partial_frame, num_pristine_bands, minimum_packet_ratio,
	                                       active_block_mask, word_count);
}

pyrowave_result pyrowave_decoder_decode_gpu_buffer(pyrowave_decoder decoder,
                                                   pyrowave_mtl_command_buffer command_buffer,
                                                   const pyrowave_gpu_buffers *buffers)
{
	if (!decoder || !command_buffer || !buffers)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	id<MTLTexture> planes[3];
	if (!validate_planes(decoder, buffers, planes))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	const auto &offsets = decoder->parser.dequant_offsets();
	const auto &payload = decoder->parser.payload();

	const size_t offsets_size = offsets.size() * sizeof(uint32_t);
	// The dequant shader can read slightly past the end of the payload, so pad.
	const size_t payload_size = payload.size() * sizeof(uint32_t) + 16;

	auto *slot = acquire_upload_slot(decoder, offsets_size, payload_size);
	if (!slot)
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;

	if (offsets_size)
		memcpy(slot->offsets.contents, offsets.data(), offsets_size);
	if (!payload.empty())
		memcpy(slot->payload.contents, payload.data(), payload.size() * sizeof(uint32_t));

	auto *cmd = (__bridge id<MTLCommandBuffer>)(command_buffer);
	if (!encode_decode_work(decoder, cmd, slot, planes))
		return PYROWAVE_ERROR_GENERIC;

	decoder->parser.mark_frame_decoded();
	return PYROWAVE_SUCCESS;
}

pyrowave_result pyrowave_decoder_decode_record_frame_gpu(pyrowave_decoder decoder,
                                                         pyrowave_mtl_command_buffer command_buffer,
                                                         const pyrowave_gpu_buffers *buffers,
                                                         const void *frame_data,
                                                         size_t frame_size)
{
	if (!decoder || !command_buffer || !buffers || !frame_data)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (frame_size < sizeof(BitstreamSequenceHeader))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	BitstreamSequenceHeader seq{};
	memcpy(&seq, frame_data, sizeof(seq));
	auto &layout = decoder->layout;

	if (seq.extended == 0 ||
	    seq.code != BITSTREAM_EXTENDED_CODE_START_OF_FRAME ||
	    seq.chroma_resolution != uint32_t(layout.chroma) ||
	    seq.width_minus_1 + 1 != uint32_t(layout.width) ||
	    seq.height_minus_1 + 1 != uint32_t(layout.height) ||
	    seq.total_blocks > uint32_t(layout.block_count_32x32))
	{
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;
	}

	id<MTLTexture> planes[3];
	if (!validate_planes(decoder, buffers, planes))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	const uint8_t *bytes = static_cast<const uint8_t *>(frame_data);
	const size_t offsets_size = size_t(layout.block_count_32x32) * sizeof(uint32_t);
	const size_t payload_bytes = frame_size - sizeof(BitstreamSequenceHeader);
	const size_t payload_alloc_size = payload_bytes + 16;

	auto *slot = acquire_upload_slot(decoder, offsets_size, payload_alloc_size);
	if (!slot)
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;

	uint32_t *dst_offsets = static_cast<uint32_t *>(slot->offsets.contents);
	memset(dst_offsets, 0xff, offsets_size);

	int decoded_blocks = 0;
	size_t offset = sizeof(BitstreamSequenceHeader);
	while (offset < frame_size)
	{
		if (frame_size - offset < sizeof(BitstreamHeader))
			return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

		uint32_t w0 = 0;
		uint32_t w1 = 0;
		memcpy(&w0, bytes + offset, sizeof(w0));
		memcpy(&w1, bytes + offset + 4, sizeof(w1));

		if (w0 == 0xFFFFFFFFu)
		{
			const uint64_t pad_bytes = 8ull + uint64_t(w1) * 4ull;
			if (pad_bytes > frame_size - offset)
				return PYROWAVE_ERROR_CORRUPT_BITSTREAM;
			offset += size_t(pad_bytes);
			continue;
		}

		BitstreamHeader header{};
		memcpy(&header, bytes + offset, sizeof(header));
		if (header.extended != 0 ||
		    header.sequence != seq.sequence ||
		    header.payload_words < (sizeof(BitstreamHeader) / sizeof(uint32_t)) ||
		    header.block_index >= uint32_t(layout.block_count_32x32))
		{
			return PYROWAVE_ERROR_CORRUPT_BITSTREAM;
		}

		const size_t rec_bytes = size_t(header.payload_words) * sizeof(uint32_t);
		if (rec_bytes > frame_size - offset)
			return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

		if (dst_offsets[header.block_index] == UINT32_MAX)
		{
			dst_offsets[header.block_index] = uint32_t((offset - sizeof(BitstreamSequenceHeader)) >> 2);
			decoded_blocks++;
		}

		offset += rec_bytes;
	}

	if (decoded_blocks < int(seq.total_blocks))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	if (payload_bytes != 0)
		memcpy(slot->payload.contents, bytes + sizeof(BitstreamSequenceHeader), payload_bytes);
	memset(static_cast<uint8_t *>(slot->payload.contents) + payload_bytes, 0, 16);

	auto *cmd = (__bridge id<MTLCommandBuffer>)(command_buffer);
	if (!encode_decode_work(decoder, cmd, slot, planes))
		return PYROWAVE_ERROR_GENERIC;

	if (decoder->parser_dirty)
	{
		decoder->parser.clear();
		decoder->parser_dirty = false;
	}
	return PYROWAVE_SUCCESS;
}

pyrowave_result pyrowave_decoder_decode_partial_record_frame_gpu(pyrowave_decoder decoder,
                                                                 pyrowave_mtl_command_buffer command_buffer,
                                                                 const pyrowave_gpu_buffers *buffers,
                                                                 const pyrowave_record_shard *shards,
                                                                 size_t shard_count,
                                                                 size_t critical_shards)
{
	if (!decoder || !command_buffer || !buffers || !shards || shard_count == 0)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (shards[0].lost || !shards[0].data || shards[0].size < sizeof(BitstreamSequenceHeader))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	if (critical_shards > shard_count)
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	for (size_t i = 0; i < critical_shards; ++i)
	{
		if (shards[i].lost || !shards[i].data)
			return PYROWAVE_ERROR_CORRUPT_BITSTREAM;
	}

	BitstreamSequenceHeader seq{};
	memcpy(&seq, shards[0].data, sizeof(seq));
	auto &layout = decoder->layout;

	if (seq.extended == 0 ||
	    seq.code != BITSTREAM_EXTENDED_CODE_START_OF_FRAME ||
	    seq.chroma_resolution != uint32_t(layout.chroma) ||
	    seq.width_minus_1 + 1 != uint32_t(layout.width) ||
	    seq.height_minus_1 + 1 != uint32_t(layout.height) ||
	    seq.total_blocks > uint32_t(layout.block_count_32x32))
	{
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;
	}

	id<MTLTexture> planes[3];
	if (!validate_planes(decoder, buffers, planes))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	size_t total_intact_bytes = 0;
	for (size_t i = 0; i < shard_count; ++i)
	{
		if (shards[i].lost)
			continue;
		if (shards[i].size > 0 && !shards[i].data)
			return PYROWAVE_ERROR_INVALID_ARGUMENT;
		const size_t skip = (i == 0) ? sizeof(BitstreamSequenceHeader) : 0;
		if (shards[i].size > skip)
			total_intact_bytes += shards[i].size - skip;
	}

	const size_t offsets_size = size_t(layout.block_count_32x32) * sizeof(uint32_t);
	const size_t payload_alloc_size = total_intact_bytes + shard_count * 4 + 16;

	auto *slot = acquire_upload_slot(decoder, offsets_size, payload_alloc_size);
	if (!slot)
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;

	uint32_t *dst_offsets = static_cast<uint32_t *>(slot->offsets.contents);
	memset(dst_offsets, 0xff, offsets_size);

	auto coarse_extent = [](int extent) -> uint32_t {
		const uint32_t aligned = std::max<uint32_t>(uint32_t((extent + 31) / 32 * 32), 128u);
		return ((aligned >> 5) + 31u) / 32u;
	};
	const uint32_t coarse_blocks = coarse_extent(layout.width) * coarse_extent(layout.height) * 4u * 3u;

	uint8_t *dst_payload = static_cast<uint8_t *>(slot->payload.contents);
	int decoded_blocks = 0;
	size_t write_pos = 0;
	bool in_sync = true;
	bool saw_loss = false;
	bool seen_fine = false;

	for (size_t s = 0; s < shard_count;)
	{
		if (shards[s].lost)
		{
			saw_loss = true;
			in_sync = false;
			++s;
			continue;
		}
		if (!in_sync)
		{
			if (!shards[s].record_start)
			{
				++s;
				continue;
			}
			in_sync = true;
		}

		size_t run_end = s;
		while (run_end < shard_count && !shards[run_end].lost)
			++run_end;

		write_pos = (write_pos + 3u) & ~size_t(3u);
		size_t run_end_pos = write_pos;
		for (size_t k = s; k < run_end; ++k)
		{
			const size_t skip = (k == 0) ? sizeof(BitstreamSequenceHeader) : 0;
			if (shards[k].size > skip)
			{
				const size_t chunk = shards[k].size - skip;
				memcpy(dst_payload + run_end_pos,
				       static_cast<const uint8_t *>(shards[k].data) + skip,
				       chunk);
				run_end_pos += chunk;
			}
		}

		size_t cur = write_pos;
		while (cur + sizeof(BitstreamHeader) <= run_end_pos)
		{
			uint32_t w0 = 0;
			uint32_t w1 = 0;
			memcpy(&w0, dst_payload + cur, sizeof(w0));
			memcpy(&w1, dst_payload + cur + 4, sizeof(w1));

			if (w0 == 0xFFFFFFFFu)
			{
				const uint64_t pad_bytes = 8ull + uint64_t(w1) * 4ull;
				if (pad_bytes > run_end_pos - cur)
					break;
				cur += size_t(pad_bytes);
				continue;
			}

			BitstreamHeader header{};
			memcpy(&header, dst_payload + cur, sizeof(header));
			if (header.extended != 0 ||
			    header.sequence != seq.sequence ||
			    header.payload_words < (sizeof(BitstreamHeader) / sizeof(uint32_t)) ||
			    header.block_index >= uint32_t(layout.block_count_32x32))
			{
				break;
			}

			const size_t rec_bytes = size_t(header.payload_words) * sizeof(uint32_t);
			if (rec_bytes > run_end_pos - cur)
				break;

			if (header.block_index >= coarse_blocks)
			{
				seen_fine = true;
			}
			else if (critical_shards == 0 && saw_loss)
			{
				return PYROWAVE_ERROR_CORRUPT_BITSTREAM;
			}

			if (dst_offsets[header.block_index] == UINT32_MAX)
			{
				dst_offsets[header.block_index] = uint32_t(cur >> 2);
				decoded_blocks++;
			}

			cur += rec_bytes;
		}

		write_pos = cur;
		s = run_end;
	}

	if (critical_shards == 0 && saw_loss && !seen_fine && decoded_blocks < int(seq.total_blocks))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	if (decoded_blocks == 0 && seq.total_blocks > 0)
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	memset(dst_payload + write_pos, 0, 16);

	auto *cmd = (__bridge id<MTLCommandBuffer>)(command_buffer);
	if (!encode_decode_work(decoder, cmd, slot, planes))
		return PYROWAVE_ERROR_GENERIC;

	if (decoder->parser_dirty)
	{
		decoder->parser.clear();
		decoder->parser_dirty = false;
	}
	return PYROWAVE_SUCCESS;
}
