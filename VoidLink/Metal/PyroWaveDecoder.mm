#import "PyroWaveDecoder.h"
#include "PyroWaveFrameParser.h"

#include <os/lock.h>
#include <pyrowave_metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>

namespace {
  constexpr size_t kMinPoolSlots = 4;
  constexpr size_t kMaxPoolSlots = 8;
  constexpr size_t kInitialPreallocSlots = 3;

  size_t computeMaxPoolSlots(int width, int height, BOOL chroma444, BOOL is10Bit) {
    const uint64_t bpp = is10Bit ? 2ULL : 1ULL;
    const uint64_t lumaBytes = uint64_t(width) * uint64_t(height) * bpp;
    const uint64_t chromaW = chroma444 ? uint64_t(width) : uint64_t(width / 2);
    const uint64_t chromaH = chroma444 ? uint64_t(height) : uint64_t(height / 2);
    const uint64_t slotBytes = lumaBytes + 2ULL * chromaW * chromaH * bpp;

    const uint64_t physRam = [NSProcessInfo processInfo].physicalMemory;
    uint64_t budgetBytes = 320ULL * 1024ULL * 1024ULL;
    size_t tierCap = kMaxPoolSlots;
    if (physRam <= 4500ULL * 1024ULL * 1024ULL) {
      budgetBytes = 160ULL * 1024ULL * 1024ULL;
      tierCap = 6;
    } else if (physRam <= 6500ULL * 1024ULL * 1024ULL) {
      budgetBytes = 224ULL * 1024ULL * 1024ULL;
      tierCap = 7;
    }

    const size_t byBudget = slotBytes > 0 ? static_cast<size_t>(budgetBytes / slotBytes) : tierCap;
    return std::clamp(byBudget, kMinPoolSlots, tierCap);
  }

  void pyroLogCallback(void *, const char *msg) {
    if (msg) {
      Log(LOG_E, @"PyroWave Metal: %s", msg);
    }
  }
}  // namespace

@implementation PyroWaveDecoder {
  id<MTLDevice> _mtlDevice;
  id<MTLCommandQueue> _commandQueue;
  bool _usesSharedCommandQueue;
  id<MTLSharedEvent> _decodeEvent;
  std::atomic<uint64_t> _decodeEventValue;
  pyrowave_device _pyroDevice;
  pyrowave_decoder _pyroDecoder;
  int _width;
  int _height;
  BOOL _chroma444;
  BOOL _is10Bit;
  os_unfair_lock _poolLock;
  size_t _maxPoolSlots;
  std::array<NSArray<id<MTLTexture>> *, kMaxPoolSlots> _slots;
  std::array<bool, kMaxPoolSlots> _slotInUse;
  std::atomic<bool> _needsZeroClear;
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
  return [self initWithDevice:device
                 commandQueue:nil
                        width:width
                       height:height
                    chroma444:chroma444
                      is10Bit:is10Bit];
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                           commandQueue:(nullable id<MTLCommandQueue>)commandQueue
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
  _slots.fill(nil);
  _slotInUse.fill(false);
  _needsZeroClear.store(false, std::memory_order_relaxed);
  _invalidated.store(false, std::memory_order_relaxed);

  if (commandQueue && commandQueue.device == _mtlDevice) {
    _commandQueue = commandQueue;
    _usesSharedCommandQueue = true;
  } else {
    if (commandQueue && commandQueue.device != _mtlDevice) {
      Log(LOG_W, @"PyroWaveDecoder shared commandQueue device mismatch; creating dedicated queue");
    }
    _commandQueue = [_mtlDevice newCommandQueue];
    _usesSharedCommandQueue = false;
  }
  _decodeEventValue.store(0, std::memory_order_relaxed);
  if (_usesSharedCommandQueue) {
    _decodeEvent = nil;
  } else {
    _decodeEvent = _commandQueue ? [_mtlDevice newSharedEvent] : nil;
    if (!_decodeEvent) {
      return nil;
    }
  }
  if (!_commandQueue) {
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

  _maxPoolSlots = computeMaxPoolSlots(width, height, chroma444, is10Bit);
  const size_t prealloc = std::min(kInitialPreallocSlots, _maxPoolSlots);
  for (size_t s = 0; s < prealloc; s++) {
    _slots[s] = [self allocateSlotTextures];
    if (!_slots[s]) {
      [self invalidate];
      return nil;
    }
  }

  Log(LOG_I, @"PyroWaveDecoder initialized (%dx%d %@ %@, pool=%zu/%zu)",
      width,
      height,
      chroma444 ? @"4:4:4" : @"4:2:0",
      is10Bit ? @"10-bit" : @"8-bit",
      prealloc,
      _maxPoolSlots);

  return self;
}

- (nullable NSArray<id<MTLTexture>> *)allocateSlotTextures {
  const MTLPixelFormat planeFmt = _is10Bit ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
  const int chromaW = _chroma444 ? _width : _width / 2;
  const int chromaH = _chroma444 ? _height : _height / 2;

  id<MTLTexture> planes[3];
  for (int p = 0; p < 3; p++) {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:planeFmt
                                                                                    width:(NSUInteger)(p == 0 ? _width : chromaW)
                                                                                   height:(NSUInteger)(p == 0 ? _height : chromaH)
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    planes[p] = [_mtlDevice newTextureWithDescriptor:desc];
    if (!planes[p]) {
      return nil;
    }
  }
  return @[planes[0], planes[1], planes[2]];
}

- (int)acquireSlotWithPlanes:(NSArray<id<MTLTexture>> * _Nullable * _Nonnull)outPlanes {
  *outPlanes = nil;
  int lazySlot = -1;

  os_unfair_lock_lock(&_poolLock);
  if (!_invalidated.load(std::memory_order_acquire)) {
    for (size_t i = 0; i < _maxPoolSlots; i++) {
      if (!_slotInUse[i] && _slots[i] != nil) {
        _slotInUse[i] = true;
        *outPlanes = _slots[i];
        os_unfair_lock_unlock(&_poolLock);
        return static_cast<int>(i);
      }
    }
    for (size_t i = 0; i < _maxPoolSlots; i++) {
      if (!_slotInUse[i] && _slots[i] == nil) {
        _slotInUse[i] = true;
        lazySlot = static_cast<int>(i);
        break;
      }
    }
  }
  os_unfair_lock_unlock(&_poolLock);

  if (lazySlot < 0) {
    return -1;
  }

  NSArray<id<MTLTexture>> *planes = [self allocateSlotTextures];
  os_unfair_lock_lock(&_poolLock);
  if (planes && !_invalidated.load(std::memory_order_acquire)) {
    _slots[lazySlot] = planes;
    *outPlanes = planes;
    os_unfair_lock_unlock(&_poolLock);
    return lazySlot;
  }
  _slotInUse[lazySlot] = false;
  os_unfair_lock_unlock(&_poolLock);
  return -1;
}

- (void)releaseSlot:(int)slotIndex {
  if (slotIndex < 0 || slotIndex >= static_cast<int>(kMaxPoolSlots)) {
    return;
  }
  os_unfair_lock_lock(&_poolLock);
  _slotInUse[slotIndex] = false;
  os_unfair_lock_unlock(&_poolLock);
}

- (nullable NSArray<id<MTLTexture>> *)encodeDecodeSlotWithWork:(BOOL (^)(id<MTLCommandBuffer> cmdBuf, const pyrowave_gpu_buffers *gpuBufs))workBlock
                                                    readyEvent:(id<MTLSharedEvent> _Nullable * _Nonnull)outReadyEvent
                                                    readyValue:(uint64_t * _Nonnull)outReadyValue
                                             completionHandler:(nullable void (^)(BOOL ok))completionHandler
                                                  releaseBlock:(void (^ _Nullable * _Nonnull)(void))outReleaseBlock {
  *outReadyEvent = nil;
  *outReadyValue = 0;
  *outReleaseBlock = nil;
  if (_invalidated.load(std::memory_order_acquire) || !_pyroDecoder || !_commandQueue ||
      (!_usesSharedCommandQueue && !_decodeEvent)) {
    return nil;
  }

  NSArray<id<MTLTexture>> *planes = nil;
  const int slotIndex = [self acquireSlotWithPlanes:&planes];
  if (slotIndex < 0 || !planes) {
    static std::atomic<uint64_t> dropCount {0};
    const uint64_t count = dropCount.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count == 1 || (count % 60) == 0) {
      Log(LOG_W, @"PyroWaveDecoder texture pool exhausted (%llu dropped frames)", (unsigned long long)count);
    }
    return nil;
  }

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

  if (_needsZeroClear.exchange(false, std::memory_order_acq_rel)) {
    pyrowave_decoder_invalidate_zero_state(_pyroDecoder);
  }

  if (!workBlock(cmdBuf, &gpuBufs)) {
    [self releaseSlot:slotIndex];
    return nil;
  }

  uint64_t signalValue = 0;
  id<MTLSharedEvent> decodeEvent = _usesSharedCommandQueue ? nil : _decodeEvent;
  if (decodeEvent) {
    signalValue = _decodeEventValue.fetch_add(1, std::memory_order_relaxed) + 1;
    [cmdBuf encodeSignalEvent:decodeEvent value:signalValue];
  }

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
      PyroWaveDecoder *strongSelf = weakSelf;
      if (strongSelf) {
        strongSelf->_needsZeroClear.store(true, std::memory_order_release);
      }
      if (decodeEvent && decodeEvent.signaledValue < signalValue) {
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

- (nullable NSArray<id<MTLTexture>> *)decodeFrameData:(const uint8_t *)data
                                               length:(size_t)length
                                           readyEvent:(id<MTLSharedEvent> _Nullable * _Nonnull)outReadyEvent
                                           readyValue:(uint64_t * _Nonnull)outReadyValue
                                    completionHandler:(nullable void (^)(BOOL ok))completionHandler
                                         releaseBlock:(void (^ _Nullable * _Nonnull)(void))outReleaseBlock {
  if (!data || length == 0) {
    *outReadyEvent = nil;
    *outReadyValue = 0;
    *outReleaseBlock = nil;
    return nil;
  }

  return [self encodeDecodeSlotWithWork:^BOOL(id<MTLCommandBuffer> cmdBuf, const pyrowave_gpu_buffers *gpuBufs) {
    if (length >= 8 && (pyrowave_client::read_u32_le(data) >> 31) != 0) {
      return pyrowave_decoder_decode_record_frame_gpu(
               _pyroDecoder,
               (__bridge pyrowave_mtl_command_buffer)cmdBuf,
               gpuBufs,
               data,
               length) == PYROWAVE_SUCCESS;
    }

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
      return NO;
    }

    return pyrowave_decoder_decode_gpu_buffer(_pyroDecoder, (__bridge pyrowave_mtl_command_buffer)cmdBuf, gpuBufs) == PYROWAVE_SUCCESS;
  }
                             readyEvent:outReadyEvent
                             readyValue:outReadyValue
                      completionHandler:completionHandler
                           releaseBlock:outReleaseBlock];
}

- (nullable NSArray<id<MTLTexture>> *)decodePartialFrameShards:(const void *)shards
                                                    shardCount:(size_t)shardCount
                                                criticalShards:(size_t)criticalShards
                                                    readyEvent:(id<MTLSharedEvent> _Nullable * _Nonnull)outReadyEvent
                                                    readyValue:(uint64_t * _Nonnull)outReadyValue
                                             completionHandler:(nullable void (^)(BOOL ok))completionHandler
                                                  releaseBlock:(void (^ _Nullable * _Nonnull)(void))outReleaseBlock {
  if (!shards || shardCount == 0) {
    *outReadyEvent = nil;
    *outReadyValue = 0;
    *outReleaseBlock = nil;
    return nil;
  }

  const auto *recordShards = static_cast<const pyrowave_record_shard *>(shards);
  return [self encodeDecodeSlotWithWork:^BOOL(id<MTLCommandBuffer> cmdBuf, const pyrowave_gpu_buffers *gpuBufs) {
    return pyrowave_decoder_decode_partial_record_frame_gpu(
             _pyroDecoder,
             (__bridge pyrowave_mtl_command_buffer)cmdBuf,
             gpuBufs,
             recordShards,
             shardCount,
             criticalShards) == PYROWAVE_SUCCESS;
  }
                             readyEvent:outReadyEvent
                             readyValue:outReadyValue
                      completionHandler:completionHandler
                           releaseBlock:outReleaseBlock];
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
  for (size_t i = 0; i < kMaxPoolSlots; i++) {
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
