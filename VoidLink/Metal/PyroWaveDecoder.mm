#import "PyroWaveDecoder.h"
#include "PyroWaveFrameParser.h"

#include <os/lock.h>
#include <pyrowave_metal.h>

#include <array>
#include <atomic>
#include <memory>

namespace {
  constexpr size_t kPoolSlots = 6;

  void pyroLogCallback(void *, const char *msg) {
    if (msg) {
      Log(LOG_E, @"PyroWave Metal: %s", msg);
    }
  }
}  // namespace

@implementation PyroWaveDecoder {
  id<MTLDevice> _mtlDevice;
  id<MTLCommandQueue> _commandQueue;
  id<MTLSharedEvent> _decodeEvent;
  std::atomic<uint64_t> _decodeEventValue;
  pyrowave_device _pyroDevice;
  pyrowave_decoder _pyroDecoder;
  int _width;
  int _height;
  BOOL _chroma444;
  BOOL _is10Bit;
  os_unfair_lock _poolLock;
  std::array<NSArray<id<MTLTexture>> *, kPoolSlots> _slots;
  std::array<bool, kPoolSlots> _slotInUse;
  std::atomic<bool> _invalidated;
}

+ (BOOL)isSupported {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  return device != nil && pyrowave_device_is_supported((__bridge pyrowave_mtl_device)device);
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(int)width
                                 height:(int)height
                              chroma444:(BOOL)chroma444
                                is10Bit:(BOOL)is10Bit {
  self = [super init];
  if (!self) {
    return nil;
  }
  if (!device || width <= 0 || height <= 0 || (!chroma444 && ((width & 1) != 0 || (height & 1) != 0))) {
    return nil;
  }

  _mtlDevice = device;
  _width = width;
  _height = height;
  _chroma444 = chroma444;
  _is10Bit = is10Bit;
  _poolLock = OS_UNFAIR_LOCK_INIT;
  _slotInUse.fill(false);
  _invalidated.store(false, std::memory_order_relaxed);

  _commandQueue = [_mtlDevice newCommandQueue];
  _decodeEventValue.store(0, std::memory_order_relaxed);
  _decodeEvent = _commandQueue ? [_mtlDevice newSharedEvent] : nil;
  if (!_commandQueue || !_decodeEvent) {
    return nil;
  }

  pyrowave_device_create_info devInfo {};
  devInfo.mtl_device = (__bridge pyrowave_mtl_device)_mtlDevice;
  devInfo.message_callback = &pyroLogCallback;
  if (pyrowave_device_create(&devInfo, &_pyroDevice) != PYROWAVE_SUCCESS || !_pyroDevice) {
    [self invalidate];
    return nil;
  }

  pyrowave_decoder_create_info decInfo {};
  decInfo.device = _pyroDevice;
  decInfo.width = width;
  decInfo.height = height;
  decInfo.chroma = chroma444 ? PYROWAVE_CHROMA_SUBSAMPLING_444 : PYROWAVE_CHROMA_SUBSAMPLING_420;
  if (pyrowave_decoder_create(&decInfo, &_pyroDecoder) != PYROWAVE_SUCCESS || !_pyroDecoder) {
    [self invalidate];
    return nil;
  }

  const MTLPixelFormat planeFmt = is10Bit ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
  const int chromaW = chroma444 ? width : width / 2;
  const int chromaH = chroma444 ? height : height / 2;

  for (size_t s = 0; s < kPoolSlots; s++) {
    id<MTLTexture> planes[3];
    for (int p = 0; p < 3; p++) {
      MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:planeFmt
                                                                                      width:(NSUInteger)(p == 0 ? width : chromaW)
                                                                                     height:(NSUInteger)(p == 0 ? height : chromaH)
                                                                                  mipmapped:NO];
      desc.storageMode = MTLStorageModePrivate;
      desc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
      planes[p] = [_mtlDevice newTextureWithDescriptor:desc];
      if (!planes[p]) {
        [self invalidate];
        return nil;
      }
    }
    _slots[s] = @[planes[0], planes[1], planes[2]];
  }

  return self;
}

- (int)acquireSlot {
  os_unfair_lock_lock(&_poolLock);
  int chosen = -1;
  for (size_t i = 0; i < kPoolSlots; i++) {
    if (!_slotInUse[i] && _slots[i] != nil) {
      _slotInUse[i] = true;
      chosen = static_cast<int>(i);
      break;
    }
  }
  os_unfair_lock_unlock(&_poolLock);
  return chosen;
}

- (void)releaseSlot:(int)slotIndex {
  if (slotIndex < 0 || slotIndex >= static_cast<int>(kPoolSlots)) {
    return;
  }
  os_unfair_lock_lock(&_poolLock);
  _slotInUse[slotIndex] = false;
  os_unfair_lock_unlock(&_poolLock);
}

- (nullable NSArray<id<MTLTexture>> *)decodeFrameData:(const uint8_t *)data
                                               length:(size_t)length
                                           readyEvent:(id<MTLSharedEvent> _Nullable * _Nonnull)outReadyEvent
                                           readyValue:(uint64_t * _Nonnull)outReadyValue
                                    completionHandler:(nullable void (^)(BOOL ok))completionHandler
                                         releaseBlock:(void (^ _Nullable * _Nonnull)(void))outReleaseBlock {
  *outReadyEvent = nil;
  *outReadyValue = 0;
  *outReleaseBlock = nil;
  if (_invalidated.load(std::memory_order_acquire) || !_pyroDecoder || !_decodeEvent || !data || length == 0) {
    return nil;
  }

  const int slotIndex = [self acquireSlot];
  if (slotIndex < 0) {
    return nil;
  }
  NSArray<id<MTLTexture>> *planes = _slots[slotIndex];

  id<MTLCommandBuffer> cmdBuf = [_commandQueue commandBuffer];
  if (!cmdBuf) {
    [self releaseSlot:slotIndex];
    return nil;
  }

  pyrowave_gpu_buffers gpuBufs {
    {
      (__bridge pyrowave_mtl_texture)planes[0],
      (__bridge pyrowave_mtl_texture)planes[1],
      (__bridge pyrowave_mtl_texture)planes[2],
    }
  };

  if (length >= 8 && (pyrowave_client::read_u32_le(data) >> 31) != 0) {
    if (pyrowave_decoder_decode_record_frame_gpu(
          _pyroDecoder,
          (__bridge pyrowave_mtl_command_buffer)cmdBuf,
          &gpuBufs,
          data,
          length) != PYROWAVE_SUCCESS) {
      [self releaseSlot:slotIndex];
      return nil;
    }
  } else {
    pyrowave_decoder_clear(_pyroDecoder);

    pyrowave_decoder dec = _pyroDecoder;
    const bool parsed = pyrowave_client::parse_frame(
      data,
      length,
      _width,
      _height,
      _chroma444 != NO,
      [dec](const uint8_t *pkt, size_t pktSize) {
        return pyrowave_decoder_push_packet(dec, pkt, pktSize) == PYROWAVE_SUCCESS;
      }
    );
    if (!parsed || !pyrowave_decoder_decode_is_ready(_pyroDecoder, false)) {
      [self releaseSlot:slotIndex];
      return nil;
    }

    if (pyrowave_decoder_decode_gpu_buffer(_pyroDecoder, (__bridge pyrowave_mtl_command_buffer)cmdBuf, &gpuBufs) != PYROWAVE_SUCCESS) {
      [self releaseSlot:slotIndex];
      return nil;
    }
  }

  const uint64_t signalValue = _decodeEventValue.fetch_add(1, std::memory_order_relaxed) + 1;
  id<MTLSharedEvent> decodeEvent = _decodeEvent;
  [cmdBuf encodeSignalEvent:decodeEvent value:signalValue];

  __weak PyroWaveDecoder *weakSelf = self;
  auto pendingRefs = std::make_shared<std::atomic<int>>(2);
  auto releaseSlotWhenDone = [weakSelf, slotIndex, pendingRefs]() {
    if (pendingRefs->fetch_sub(1, std::memory_order_acq_rel) == 1) {
      PyroWaveDecoder *strongSelf = weakSelf;
      if (strongSelf) {
        [strongSelf releaseSlot:slotIndex];
      }
    }
  };

  void (^completionCopy)(BOOL) = completionHandler ? [completionHandler copy] : nil;
  [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    const BOOL ok = (cb.status == MTLCommandBufferStatusCompleted);
    if (!ok) {
      Log(LOG_E, @"PyroWave decode command buffer failed: %@", cb.error);
      if (decodeEvent.signaledValue < signalValue) {
        decodeEvent.signaledValue = signalValue;
      }
    }
    releaseSlotWhenDone();
    if (completionCopy) {
      completionCopy(ok);
    }
  }];

  [cmdBuf commit];

  *outReadyEvent = decodeEvent;
  *outReadyValue = signalValue;

  auto frameReleased = std::make_shared<std::atomic<bool>>(false);
  *outReleaseBlock = [frameReleased, releaseSlotWhenDone]() {
    if (frameReleased->exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    releaseSlotWhenDone();
  };
  return planes;
}

- (void)invalidate {
  _invalidated.store(true, std::memory_order_release);
  if (_pyroDecoder) {
    pyrowave_decoder_destroy(_pyroDecoder);
    _pyroDecoder = nullptr;
  }
  if (_pyroDevice) {
    pyrowave_device_destroy(_pyroDevice);
    _pyroDevice = nullptr;
  }
  os_unfair_lock_lock(&_poolLock);
  for (size_t i = 0; i < kPoolSlots; i++) {
    _slots[i] = nil;
    _slotInUse[i] = false;
  }
  os_unfair_lock_unlock(&_poolLock);
  _decodeEvent = nil;
  _commandQueue = nil;
}

- (void)dealloc {
  [self invalidate];
}

@end
