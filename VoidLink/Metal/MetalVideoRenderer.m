//
//  MetalVideoRenderer.m
//
//  Created by Andy Grundman.
//  Ported to VoidLink by Acaki.
//  Copyright (c) 2025 Moonlight Stream. All rights reserved.
//

#import "VoidLink-Swift.h"
#import "MetalVideoRenderer.h"
#import "FrameQueue.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <simd/simd.h>
#import "ImGuiPlots.h"

#include <Limelight.h>
#include <stdatomic.h>

#define MAX_VIDEO_PLANES 3
#define MAX_PYROWAVE_PIPELINES 6

struct CscParams {
    vector_float3 matrix[3];
    vector_float3 offsets;
};

struct ParamBuffer {
    struct CscParams cscParams;
};

static const struct CscParams k_CscParams_Bt601Lim = {
    // CSC Matrix
    {{1.1644f, 0.0f, 1.5960f}, {1.1644f, -0.3917f, -0.8129f}, {1.1644f, 2.0172f, 0.0f}},

    // Offsets
    {16.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f},
};
static const struct CscParams k_CscParams_Bt601Full = {
    {
        {1.0f, 0.0f, 1.4020f},
        {1.0f, -0.3441f, -0.7141f},
        {1.0f, 1.7720f, 0.0f},
    },
    {0.0f, 128.0f / 255.0f, 128.0f / 255.0f},
};
static const struct CscParams k_CscParams_Bt709Lim = {
    {
        {1.1644f, 0.0f, 1.7927f},
        {1.1644f, -0.2132f, -0.5329f},
        {1.1644f, 2.1124f, 0.0f},
    },
    {16.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f},
};
static const struct CscParams k_CscParams_Bt709Full = {
    {
        {1.0f, 0.0f, 1.5748f},
        {1.0f, -0.1873f, -0.4681f},
        {1.0f, 1.8556f, 0.0f},
    },
    {0.0f, 128.0f / 255.0f, 128.0f / 255.0f},
};
static const struct CscParams k_CscParams_Bt2020Lim = {
    {
        {1.1644f, 0.0f, 1.6781f},
        {1.1644f, -0.1874f, -0.6505f},
        {1.1644f, 2.1418f, 0.0f},
    },
    {16.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f},
};

static const struct CscParams k_CscParams_Bt2020Lim_10bit = {
    {
        {1.1644f, 0.0f, 1.6781f},
        {1.1644f, -0.1874f, -0.6505f},
        {1.1644f, 2.1418f, 0.0f},
    },
    {64.0f / 1023.0f, 512.0f / 1023.0f, 512.0f / 1023.0f},
};

static const struct CscParams k_CscParams_Bt2020Full = {
    {
        {1.0f, 0.0f, 1.4746f},
        {1.0f, -0.1646f, -0.5714f},
        {1.0f, 1.8814f, 0.0f},
    },
    {0.0f, 128.0f / 255.0f, 128.0f / 255.0f},
};

static const struct CscParams k_CscParams_Bt2020Full_10bit = {
    {
        {1.0f, 0.0f, 1.4746f},
        {1.0f, -0.1646f, -0.5714f},
        {1.0f, 1.8814f, 0.0f},
    },
    {0.0f, 512.0f / 1023.0f, 512.0f / 1023.0f},
};

struct Vertex {
    vector_float4 position;
    vector_float2 texCoord;
};

static const NSUInteger MaxFramesInFlight = 3;

// EDR tone-mapping is possible but it's unclear how
// best to tone-map Windows content
static BOOL useEDR = YES;

// Name of the colorspace most recently applied to the layer, for the stats overlay.
// Class-level because the stats path only has access to the class; guarded by a lock
// since it is written on the render thread and read from other threads, and multiple
// renderer instances can briefly overlap during a session switch.
static NSString *__currentColorSpace;
static __weak MetalVideoRenderer *sActiveRenderer = nil;

static void setCurrentColorSpaceName(NSString *name) {
    @synchronized ([MetalVideoRenderer class]) {
        __currentColorSpace = name;
    }
}

static NSString *pixelFormatName(MTLPixelFormat format) {
    switch (format) {
        case MTLPixelFormatBGRA8Unorm:
            return @"MTLPixelFormatBGRA8Unorm";
        case MTLPixelFormatBGRA10_XR:
            return @"MTLPixelFormatBGRA10_XR";
        case MTLPixelFormatRGBA16Float:
            return @"MTLPixelFormatRGBA16Float";
        default:
            return [NSString stringWithFormat:@"Unknown: %lu", (unsigned long)format];
    }
}

typedef struct {
    CVMetalTextureRef refs[MAX_VIDEO_PLANES];
    size_t count;
} FrameMetalTextures;

@implementation MetalVideoRenderer {
    dispatch_queue_t _sq;
    id<MTLDevice> _device;
    float _framerate;
    FramePacingMode _framePacingMode;
    NSUInteger _maxFramesInFlight;
    id<ConnectionCallbacks> _callbacks;
    id<MTLCommandQueue> _commandQueue;
    id<MTLLibrary> _shaderLibrary;
    id<MTLFunction> _vsDrawFunction;
    id<MTLRenderPipelineState> _videoPipelineState[MAX_VIDEO_PLANES];
    MTLPixelFormat _videoPipelinePixelFormat[MAX_VIDEO_PLANES];
    id<MTLRenderPipelineState> _pyrowavePipelineStates[MAX_PYROWAVE_PIPELINES];
    MTLPixelFormat _pyrowavePipelineFormats[MAX_PYROWAVE_PIPELINES];
    BOOL _pyrowavePipelineLinearFlags[MAX_PYROWAVE_PIPELINES];
    BOOL _pyrowavePipeline10BitFlags[MAX_PYROWAVE_PIPELINES];
    NSUInteger _pyrowavePipelineCount;
    BOOL _usingLinearEDR;
    BOOL _lastIsHdr;
    BOOL _lastIs10Bit;
    BOOL _supportsBGRA10XR;
    MTLPixelFormat _requestedLayerPixelFormat;
    NSString *_requestedLayerColorSpaceName;
    BOOL _requestedLayerEDR;
    BOOL _requestedLayerUsesLinearEDR;
    uint64_t _desiredLayerConfigGen;
    atomic_uint_fast64_t _appliedLayerConfigGen;
    NSCondition *_layerConfigCondition;
    atomic_bool _isStoppingAtomic;
    atomic_bool _isShutDown;
    MTLRenderPassDescriptor *_renderPassDescriptor;
    CVMetalTextureCacheRef _textureCache;

    float _currentEDRHeadroom;
    int _lastColorSpace;
    BOOL _lastFullRange;
    size_t _lastFrameWidth;
    size_t _lastFrameHeight;
    size_t _lastDrawableWidth;
    size_t _lastDrawableHeight;
    id<MTLBuffer> _CscParamsBuffer;
    id<MTLBuffer> _VideoVertexBuffer;
    
    CFStringRef _nonFullHdrColorSpace;
    MTLPixelFormat _nonFullHdrPixelFormat;

    // https://developer.apple.com/documentation/metal/synchronizing-cpu-and-gpu-work?language=objc
    dispatch_semaphore_t _inFlightSemaphore;
    atomic_int _acquiredSlots;
}

@synthesize commandQueue = _commandQueue;
@synthesize inFlightSemaphore = _inFlightSemaphore;

+ (BOOL)supportsBGRA10XRForDevice:(nullable id<MTLDevice>)device {
#if TARGET_OS_SIMULATOR
    (void)device;
    return NO;
#else
    if (!device) {
        return NO;
    }
    if (@available(iOS 13.0, tvOS 13.0, *)) {
        return [device supportsFamily:MTLGPUFamilyApple3];
    }
    return NO;
#endif
}

- (BOOL)isStopping {
    return atomic_load_explicit(&_isStoppingAtomic, memory_order_acquire) ? YES : NO;
}

- (void)setIsStopping:(BOOL)isStopping {
    const bool next = isStopping ? true : false;
    const bool prev = atomic_exchange_explicit(&_isStoppingAtomic, next, memory_order_acq_rel);
    if (next && !prev && _layerConfigCondition) {
        [_layerConfigCondition lock];
        [_layerConfigCondition broadcast];
        [_layerConfigCondition unlock];
    }
}

- (void)scheduleLayerUpdateWithBlock:(void (^)(void))applyBlock {
    const uint64_t gen = ++_desiredLayerConfigGen;
    __weak MetalVideoRenderer *weakSelf = self;
    void (^wrappedBlock)(void) = ^{
        MetalVideoRenderer *strongSelf = weakSelf;
        if (!strongSelf || atomic_load_explicit(&strongSelf->_isShutDown, memory_order_acquire)) {
            return;
        }
        applyBlock();
        [strongSelf->_layerConfigCondition lock];
        atomic_store_explicit(&strongSelf->_appliedLayerConfigGen, gen, memory_order_release);
        [strongSelf->_layerConfigCondition broadcast];
        [strongSelf->_layerConfigCondition unlock];
    };
    if ([NSThread isMainThread]) {
        wrappedBlock();
    } else {
        dispatch_async(dispatch_get_main_queue(), wrappedBlock);
    }
}

- (BOOL)waitForPendingLayerConfig {
    const uint64_t targetGen = _desiredLayerConfigGen;
    if (atomic_load_explicit(&_appliedLayerConfigGen, memory_order_acquire) >= targetGen) {
        return YES;
    }

    const CFTimeInterval deadline = CACurrentMediaTime() + 0.05;
    [_layerConfigCondition lock];
    while (atomic_load_explicit(&_appliedLayerConfigGen, memory_order_acquire) < targetGen) {
        if (self.isStopping ||
            atomic_load_explicit(&_isShutDown, memory_order_acquire) ||
            [NSThread currentThread].isCancelled) {
            [_layerConfigCondition unlock];
            return NO;
        }
        CFTimeInterval now = CACurrentMediaTime();
        if (now >= deadline) {
            [_layerConfigCondition unlock];
            return NO;
        }
        CFTimeInterval step = fmin(0.01, deadline - now);
        [_layerConfigCondition waitUntilDate:[NSDate dateWithTimeIntervalSinceNow:step]];
    }
    [_layerConfigCondition unlock];
    return YES;
}

- (nullable id<MTLLibrary>)ensureShaderLibrary {
    if (!_shaderLibrary) {
        _shaderLibrary = [_device newDefaultLibrary];
    }
    return _shaderLibrary;
}

- (nullable id<MTLRenderPipelineState>)pyrowavePipelineForPixelFormat:(MTLPixelFormat)pixelFormat
                                                            useLinear:(BOOL)useLinear
                                                              is10Bit:(BOOL)is10Bit {
    for (NSUInteger i = 0; i < _pyrowavePipelineCount; i++) {
        if (_pyrowavePipelineStates[i] &&
            _pyrowavePipelineFormats[i] == pixelFormat &&
            _pyrowavePipelineLinearFlags[i] == useLinear &&
            _pyrowavePipeline10BitFlags[i] == is10Bit) {
            return _pyrowavePipelineStates[i];
        }
    }

    id<MTLLibrary> library = [self ensureShaderLibrary];
    if (!library) {
        Log(LOG_E, @"Failed to load default Metal shader library");
        return nil;
    }
    if (!_vsDrawFunction) {
        _vsDrawFunction = [library newFunctionWithName:@"vs_draw"];
    }
    NSString *fragName = useLinear ? @"yuvToLinearTriplanar"
                                   : (is10Bit ? @"ps_draw_triplanar_10bit" : @"ps_draw_triplanar_8bit");
    id<MTLFunction> fragFunc = [library newFunctionWithName:fragName];
    if (!_vsDrawFunction || !fragFunc) {
        Log(LOG_E, @"Missing Metal shader functions for PyroWave (%@)", fragName);
        return nil;
    }

    MTLRenderPipelineDescriptor *pipelineDesc = [MTLRenderPipelineDescriptor new];
    pipelineDesc.colorAttachments[0].pixelFormat = pixelFormat;
    pipelineDesc.vertexBuffers[0].mutability = MTLMutabilityImmutable;
    pipelineDesc.vertexFunction = _vsDrawFunction;
    pipelineDesc.fragmentFunction = fragFunc;

    NSError *error = nil;
    id<MTLRenderPipelineState> pipeline = [_device newRenderPipelineStateWithDescriptor:pipelineDesc error:&error];
    if (!pipeline) {
        Log(LOG_E, @"Failed to create PyroWave pipeline state (%@, fmt=%lu): %@", fragName, (unsigned long)pixelFormat, error);
        return nil;
    }

    NSUInteger slot = (_pyrowavePipelineCount < MAX_PYROWAVE_PIPELINES) ? _pyrowavePipelineCount++ : 0;
    _pyrowavePipelineStates[slot] = pipeline;
    _pyrowavePipelineFormats[slot] = pixelFormat;
    _pyrowavePipelineLinearFlags[slot] = useLinear;
    _pyrowavePipeline10BitFlags[slot] = is10Bit;
    return pipeline;
}

- (void)prewarmPyroWavePipelines {
    if (![self ensureShaderLibrary]) {
        return;
    }
    [self pyrowavePipelineForPixelFormat:MTLPixelFormatBGRA8Unorm useLinear:NO is10Bit:NO];
    [self pyrowavePipelineForPixelFormat:(_supportsBGRA10XR ? MTLPixelFormatBGRA10_XR : MTLPixelFormatBGRA8Unorm)
                               useLinear:NO
                                 is10Bit:YES];
    if (_hdrEnabled) {
        [self pyrowavePipelineForPixelFormat:MTLPixelFormatRGBA16Float useLinear:YES is10Bit:YES];
    }
}

- (instancetype)initWithMetalDevice:(id<MTLDevice>)device drawablePixelFormat:(MTLPixelFormat)drawablePixelFormat settings:(TemporarySettings* )currentSettings {
    self = [super init];
    if (self) {
        _sq = dispatch_queue_create("com.moonlight.MetalVideoRenderer",
                                    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        _averageGPUTime = (1.0f / currentSettings.framerate.floatValue) / 2;
        _device = device;
        _colorPixelFormat = drawablePixelFormat;
        _framerate = currentSettings.framerate.floatValue;
        _framePacingMode = (FramePacingMode)[currentSettings.framePacingMode integerValue];
        _maxFramesInFlight = (_framePacingMode == FramePacingModeOff) ? 2 : MaxFramesInFlight;
        _hdrEnabled = currentSettings.enableHdr;
        _commandQueue = [_device newCommandQueue];
        _currentEDRHeadroom = 1.0f;
        _lastColorSpace = -1;
        _lastFullRange = NO;
        
        // Initialize default CSC parameters buffer with BT.601 limited range
        struct ParamBuffer defaultParamBuffer;
        defaultParamBuffer.cscParams = k_CscParams_Bt601Lim;
        MTLResourceOptions bufferOptions = MTLResourceStorageModeShared;
        _CscParamsBuffer = [_device newBufferWithBytes:(void *)&defaultParamBuffer length:sizeof(defaultParamBuffer) options:bufferOptions];
        _lastPresented = 0.0f;
        _inFlightSemaphore = dispatch_semaphore_create(_maxFramesInFlight);
        atomic_init(&_acquiredSlots, 0);
        _supportsBGRA10XR = [MetalVideoRenderer supportsBGRA10XRForDevice:_device];
        _requestedLayerPixelFormat = drawablePixelFormat;
        _requestedLayerColorSpaceName = (__bridge NSString *)kCGColorSpaceITUR_709;
        _requestedLayerEDR = NO;
        _requestedLayerUsesLinearEDR = NO;
        _desiredLayerConfigGen = 0;
        atomic_init(&_appliedLayerConfigGen, 0);
        _layerConfigCondition = [[NSCondition alloc] init];
        atomic_init(&_isStoppingAtomic, false);
        atomic_init(&_isShutDown, false);

        CFStringRef keys[1] = {kCVMetalTextureUsage};
        NSUInteger values[1] = {MTLTextureUsageShaderRead};
        CFDictionaryRef cacheAttributes = CFDictionaryCreate(kCFAllocatorDefault, (const void **)keys, (const void **)values, 1, NULL, NULL);
        CVMetalTextureCacheCreate(kCFAllocatorDefault, cacheAttributes, _device, NULL, &_textureCache);
        CFRelease(cacheAttributes);

        _renderPassDescriptor = [MTLRenderPassDescriptor new];
        _renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        _renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        _renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
        
        if (@available(iOS 14.0, *)) _nonFullHdrColorSpace = kCGColorSpaceITUR_2100_PQ;
        else _nonFullHdrColorSpace =  kCGColorSpaceITUR_2020;
        _nonFullHdrPixelFormat = _supportsBGRA10XR ? MTLPixelFormatBGRA10_XR : MTLPixelFormatRGBA16Float;

        [self prewarmPyroWavePipelines];

        @synchronized ([MetalVideoRenderer class]) {
            sActiveRenderer = self;
        }
    }
    return self;
}

- (void)dealloc {
    Log(LOG_I, @"MetalVideoRenderer dealloc");

    @synchronized ([MetalVideoRenderer class]) {
        if (sActiveRenderer == self) {
            sActiveRenderer = nil;
        }
    }

    while (atomic_load_explicit(&_acquiredSlots, memory_order_acquire) > 0) {
        [self releaseFrameSlot];
    }

    if (_commandQueue) {
        _commandQueue = nil;
    }
    if (_CscParamsBuffer) {
        _CscParamsBuffer = nil;
    }
    if (_VideoVertexBuffer) {
        _VideoVertexBuffer = nil;
    }
    
    // Clean up pipeline states
    for (int i = 0; i < MAX_VIDEO_PLANES; i++) {
        if (_videoPipelineState[i]) {
            _videoPipelineState[i] = nil;
        }
        _videoPipelinePixelFormat[i] = MTLPixelFormatInvalid;
    }
    for (NSUInteger i = 0; i < MAX_PYROWAVE_PIPELINES; i++) {
        _pyrowavePipelineStates[i] = nil;
        _pyrowavePipelineFormats[i] = MTLPixelFormatInvalid;
    }
    _pyrowavePipelineCount = 0;
    _vsDrawFunction = nil;
    _shaderLibrary = nil;
    
    // Properly release texture cache
    if (_textureCache) {
        CFRelease(_textureCache);
        _textureCache = NULL;
    }
    
    if (_renderPassDescriptor) {
        _renderPassDescriptor = nil;
    }

    // Do NOT clear __currentColorSpace here: a new renderer instance may already be
    // live (session switch) and have set its own value.
}

#if !TARGET_OS_TV
- (void)reportMaxEDRHeadroom {
    if (@available(iOS 16.0, *)) {
        CGFloat maxHeadroom = [[PublicUtils currentScreen] potentialEDRHeadroom];
        if (maxHeadroom > 1.0) {
            LogOnce(LOG_I, @"Display supports EDR with a max headroom of %.1f", maxHeadroom);
        } else {
            LogOnce(LOG_I, @"Display does not support EDR");
        }
    } else {
        LogOnce(LOG_I, @"Display does not support EDR (iOS < 16.0)");
    }
}

- (void)pollCurrentEDRHeadroom {
    if (@available(iOS 16.0, *)) {
        CGFloat headroom = [[PublicUtils currentScreen] currentEDRHeadroom];
        if (headroom != _currentEDRHeadroom) {
            Log(LOG_I, @"EDR headroom changed to %.1f", headroom);
            _currentEDRHeadroom = (float)headroom;
        }
    }
}

- (void)setInitialEDRMetadata {
}

- (void)applyEDRFromFrame:(Frame *)frame withColorspace:(int)colorspace toLayer:(CAMetalLayer *)layer {
    // Validate input parameters
    if (!frame || !layer) {
        Log(LOG_E, @"applyEDRFromFrame called with nil frame or layer");
        return;
    }
    
    [self reportMaxEDRHeadroom];
    [self setInitialEDRMetadata];

    CFDictionaryRef ext = [frame getFormatDescExtensions];
    CFStringRef frame_trc = ext ? CFDictionaryGetValue(ext, kCVImageBufferTransferFunctionKey) : nil;
    NSString *frameTrcStr = frame_trc ? [(__bridge NSString *)frame_trc copy] : nil;
    (void)frameTrcStr;

    NSData *masteringDisplayData = nil;
    NSData *contentLightData = nil;
    if (@available(iOS 16.0, tvOS 16.0, *)) {
        CVPixelBufferRef imageBuffer = frame.imageBuffer;
        if (imageBuffer) {
            CFDataRef masteringDisplayColorVolume = CVBufferCopyAttachment(imageBuffer, kCVImageBufferMasteringDisplayColorVolumeKey, nil);
            CFDataRef contentLightLevel = CVBufferCopyAttachment(imageBuffer, kCVImageBufferContentLightLevelInfoKey, nil);
            if (masteringDisplayColorVolume) {
                masteringDisplayData = CFBridgingRelease(masteringDisplayColorVolume);
            }
            if (contentLightLevel) {
                contentLightData = CFBridgingRelease(contentLightLevel);
            }
        }
    }

    // These can only be changed on the main thread
    void (^updateLayerBlock)(void) = ^{
        if (@available(iOS 16.0, *)) {
            layer.wantsExtendedDynamicRangeContent = YES;
        }
        layer.pixelFormat = MTLPixelFormatRGBA16Float;

        CFStringRef name;
        switch (colorspace) {
            case COLORSPACE_REC_2020:
                if (@available(iOS 12.3, *)) {
                    name = kCGColorSpaceExtendedLinearITUR_2020;
                } else {
                    name = kCGColorSpaceExtendedLinearSRGB;
                }
                break;
            case COLORSPACE_REC_601:
                name = kCGColorSpaceExtendedLinearSRGB;
                break;
            case COLORSPACE_REC_709:
            default:
                name = kCGColorSpaceExtendedLinearSRGB;
                break;
        }

        CGColorSpaceRef cgColorspace = CGColorSpaceCreateWithName(name);
        layer.colorspace = cgColorspace;
        CGColorSpaceRelease(cgColorspace);

        // CAEDRMetadata is only available on iOS 16.0+
        if (@available(iOS 16.0, tvOS 16.0, *)) {
            const float opticalOutputScale = 100.0f;
            if (masteringDisplayData) {
                layer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithDisplayInfo:masteringDisplayData
                                                                    contentInfo:contentLightData
                                                             opticalOutputScale:opticalOutputScale];
                LogOnce(LOG_I, @"EDRMetadata set to colorspace %@, transfer function %@, %@",
                       layer.colorspace,
                       frameTrcStr ?: @"<none>",
                       layer.EDRMetadata);
            } else {
                layer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithMinLuminance:0.005f
                                                                    maxLuminance:1000.0f
                                                              opticalOutputScale:opticalOutputScale];
                LogOnce(LOG_I, @"EDRMetadata set (default HDR10) to colorspace %@, %@", layer.colorspace, layer.EDRMetadata);
            }
        } else {
            LogOnce(LOG_I, @"EDRMetadata not available on iOS < 16.0, colorspace %@, transfer function %@",
                   layer.colorspace,
                   frameTrcStr ?: @"<none>");
        }
    };
    
    [self scheduleLayerUpdateWithBlock:updateLayerBlock];
}
#endif

- (int)getFrameColorspaceAndRange:(Frame *)frame isFullRange:(BOOL *)isFullRange {
    if (frame.metalPlanes.count == 3) {
        *isFullRange = frame.metalFullRange;
        return frame.metalColorSpace;
    }

    CFDictionaryRef ext = [frame getFormatDescExtensions];

    // FQLog(LOG_I, @"%@", ext);

    *isFullRange = NO;

    // Return default values if format description extensions are not available, especially during resizing
    if (!ext) {
        return COLORSPACE_REC_601;
    }

    // Full Range boolean
    CFBooleanRef fullRangeRef = CFDictionaryGetValue(ext, kCMFormatDescriptionExtension_FullRangeVideo);
    if (fullRangeRef && CFGetTypeID(fullRangeRef) == CFBooleanGetTypeID()) {
        *isFullRange = CFBooleanGetValue(fullRangeRef);
    }

    // Colorspace
    CFStringRef frame_color = CFDictionaryGetValue(ext, kCVImageBufferColorPrimariesKey);
    if (frame_color && CFEqual(frame_color, kCVImageBufferColorPrimaries_ITU_R_709_2)) {
        return COLORSPACE_REC_709;
    } else if (frame_color && CFEqual(frame_color, kCVImageBufferColorPrimaries_ITU_R_2020)) {
        return COLORSPACE_REC_2020;
    }
    return COLORSPACE_REC_601;
}

- (BOOL)updateColorSpaceForFrame:(Frame *)frame toLayer:(CAMetalLayer *)layer layerDidChange:(BOOL *)layerDidChange {
    if (!frame || !layer) {
        return NO;
    }
    BOOL isMetalPlanes = (frame.metalPlanes.count == 3);
    BOOL frameIsHdr = isMetalPlanes ? frame.metalIsHdr : NO;
    BOOL frameIs10Bit = isMetalPlanes ? frame.metalIs10Bit : NO;
    BOOL fullRange = NO;
    int colorspace = [self getFrameColorspaceAndRange:frame isFullRange:&fullRange];
    if (colorspace != _lastColorSpace || fullRange != _lastFullRange ||
        (isMetalPlanes && (frameIsHdr != _lastIsHdr || frameIs10Bit != _lastIs10Bit))) {
        // Flush texture cache to avoid memory accumulation
        if (_textureCache) {
            CVMetalTextureCacheFlush(_textureCache, 0);
        }
        CGColorSpaceRef newColorSpace = nil;
        MTLPixelFormat newPixelFormat = _requestedLayerPixelFormat;
        BOOL isHDR = NO;
        _usingLinearEDR = NO;
        struct ParamBuffer paramBuffer;

        switch (colorspace) {
            case COLORSPACE_REC_709:
                newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceITUR_709);
                newPixelFormat = (isMetalPlanes && frameIs10Bit && _supportsBGRA10XR)
                    ? MTLPixelFormatBGRA10_XR
                    : MTLPixelFormatBGRA8Unorm;
                paramBuffer.cscParams = (fullRange ? k_CscParams_Bt709Full : k_CscParams_Bt709Lim);
                break;
            case COLORSPACE_REC_2020: {
                if (isMetalPlanes) {
                    isHDR = frameIsHdr;
                } else {
                    // Frames without a format description (e.g. produced for the AVSB
                    // backend) must not crash us here
                    CFDictionaryRef ext = [frame getFormatDescExtensions];
                    CFStringRef frame_trc = ext ? CFDictionaryGetValue(ext, kCVImageBufferTransferFunctionKey) : NULL;
                    if (frame_trc && CFEqual(frame_trc, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ)) {
                        isHDR = YES;
                    }
                }
                if (isHDR) {
                    newColorSpace = CGColorSpaceCreateWithName(_nonFullHdrColorSpace);
                    newPixelFormat = _nonFullHdrPixelFormat;
                    paramBuffer.cscParams = (fullRange ? k_CscParams_Bt2020Full_10bit : k_CscParams_Bt2020Lim_10bit);
                } else {
                    newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
                    newPixelFormat = _supportsBGRA10XR ? MTLPixelFormatBGRA10_XR : MTLPixelFormatBGRA8Unorm;
                    paramBuffer.cscParams = (fullRange ? k_CscParams_Bt2020Full : k_CscParams_Bt2020Lim);
                }
                break;
            }
            case COLORSPACE_REC_601:
            default:
                newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                newPixelFormat = (isMetalPlanes && frameIs10Bit && _supportsBGRA10XR)
                    ? MTLPixelFormatBGRA10_XR
                    : MTLPixelFormatBGRA8Unorm;
                paramBuffer.cscParams = (fullRange ? k_CscParams_Bt601Full : k_CscParams_Bt601Lim);
                break;
        }

        BOOL canUseEDR = NO;
#if !TARGET_OS_TV
        if (@available(iOS 16.0, tvOS 16.0, *)) {
            canUseEDR = useEDR && [CAEDRMetadata isAvailable] && _hdrEnabled && isHDR;
        }
#endif
        _usingLinearEDR = canUseEDR;

        NSString *targetLayerColorSpaceName = nil;
        if (canUseEDR) {
#if !TARGET_OS_TV
            if (colorspace == COLORSPACE_REC_2020) {
                if (@available(iOS 12.3, *)) {
                    targetLayerColorSpaceName = (__bridge NSString *)kCGColorSpaceExtendedLinearITUR_2020;
                } else {
                    targetLayerColorSpaceName = (__bridge NSString *)kCGColorSpaceExtendedLinearSRGB;
                }
            } else {
                targetLayerColorSpaceName = (__bridge NSString *)kCGColorSpaceExtendedLinearSRGB;
            }
#endif
        } else if (newColorSpace) {
            targetLayerColorSpaceName = (__bridge NSString *)CGColorSpaceGetName(newColorSpace);
        }

        MTLPixelFormat targetLayerPixelFormat = canUseEDR ? MTLPixelFormatRGBA16Float : newPixelFormat;
        BOOL targetLayerEDR = NO;
#if !TARGET_OS_TV
        if (@available(iOS 16.0, *)) {
            targetLayerEDR = canUseEDR ? YES : isHDR;
        }
#endif

        BOOL colorSpaceChanged = (targetLayerColorSpaceName != nil) &&
            (!_requestedLayerColorSpaceName || ![_requestedLayerColorSpaceName isEqualToString:targetLayerColorSpaceName]);
        BOOL pixelFormatChanged = (targetLayerPixelFormat != _requestedLayerPixelFormat);
        BOOL edrStateChanged = (targetLayerEDR != _requestedLayerEDR);
        BOOL linearEDRChanged = (canUseEDR != _requestedLayerUsesLinearEDR);

        if (colorSpaceChanged || pixelFormatChanged || edrStateChanged || linearEDRChanged) {
            *layerDidChange = YES;
            if (colorSpaceChanged && targetLayerColorSpaceName) {
                Log(LOG_I,
                    @"Frame colorspace %@ - changing MetalLayer's colorspace to %@",
                    colorspace == COLORSPACE_REC_709        ? @"REC_709"
                        : colorspace == COLORSPACE_REC_2020 ? @"REC_2020"
                        : colorspace == COLORSPACE_REC_601  ? @"REC_601 (sRGB)"
                                                            : [NSString stringWithFormat:@"Unknown: %d", colorspace],
                    targetLayerColorSpaceName);
            }
            if (pixelFormatChanged) {
                Log(LOG_I,
                    @"Frame pixel format %@ - changing MetalLayer's pixel format to %@",
                    pixelFormatName(_requestedLayerPixelFormat),
                    pixelFormatName(targetLayerPixelFormat));
            }

            _requestedLayerPixelFormat = targetLayerPixelFormat;
            _requestedLayerColorSpaceName = [targetLayerColorSpaceName copy];
            _requestedLayerEDR = targetLayerEDR;
            _requestedLayerUsesLinearEDR = canUseEDR;

#if TARGET_OS_TV
            id retainedColorSpace = newColorSpace ? CFBridgingRelease(newColorSpace) : nil;
            newColorSpace = NULL;
            NSString *colorSpaceName = retainedColorSpace ? CFBridgingRelease(CGColorSpaceCopyName((__bridge CGColorSpaceRef)retainedColorSpace)) : nil;
            [self scheduleLayerUpdateWithBlock:^{
                if (retainedColorSpace) {
                    layer.colorspace = (__bridge CGColorSpaceRef)retainedColorSpace;
                }
                layer.pixelFormat = targetLayerPixelFormat;
            }];
            setCurrentColorSpaceName(colorSpaceName);
#else
            if (canUseEDR) {
                [self applyEDRFromFrame:frame withColorspace:colorspace toLayer:layer];
                setCurrentColorSpaceName([targetLayerColorSpaceName copy]);
                if (newColorSpace) {
                    CGColorSpaceRelease(newColorSpace);
                    newColorSpace = NULL;
                }
            } else {
                id retainedColorSpace = newColorSpace ? CFBridgingRelease(newColorSpace) : nil;
                newColorSpace = NULL;
                NSString *colorSpaceName = retainedColorSpace ? CFBridgingRelease(CGColorSpaceCopyName((__bridge CGColorSpaceRef)retainedColorSpace)) : nil;
                [self scheduleLayerUpdateWithBlock:^{
                    if (@available(iOS 16.0, *)) {
                        layer.wantsExtendedDynamicRangeContent = isHDR;
                        if (!isHDR) {
                            layer.EDRMetadata = nil;
                        }
                    }
                    if (retainedColorSpace) {
                        layer.colorspace = (__bridge CGColorSpaceRef)retainedColorSpace;
                    }
                    layer.pixelFormat = targetLayerPixelFormat;
                }];
                setCurrentColorSpaceName(colorSpaceName);
            }
#endif
        } else {
            NSString *colorSpaceName = targetLayerColorSpaceName ? [targetLayerColorSpaceName copy] : nil;
            setCurrentColorSpaceName(colorSpaceName);
            if (newColorSpace) {
                CGColorSpaceRelease(newColorSpace);
                newColorSpace = NULL;
            }
        }

        // Create the new colorspace parameter buffer for our fragment shader
        MTLResourceOptions bufferOptions = MTLResourceStorageModeShared;
        id<MTLBuffer> newCscParamsBuffer = [_device newBufferWithBytes:(void *)&paramBuffer length:sizeof(paramBuffer) options:bufferOptions];
        if (!newCscParamsBuffer) {
            Log(LOG_E, @"Failed to create CSC parameters buffer");
            return NO;
        }
        
        // Replace old buffer with new one
        _CscParamsBuffer = newCscParamsBuffer;

        _lastColorSpace = colorspace;
        _lastFullRange = fullRange;
        _lastIsHdr = frameIsHdr;
        _lastIs10Bit = frameIs10Bit;
    }
    
    
    // NSLog(@"layer.pixelFormat %lu", (unsigned long)layer.pixelFormat);
    

    return YES;
}

- (void)scaleSource:(CGRect *)src toDest:(CGRect *)dst {
    int dstH = ceilf((float)dst->size.width * src->size.height / src->size.width);
    int dstW = ceilf((float)dst->size.height * src->size.width / src->size.height);

    if (dstH > dst->size.height) {
        dst->origin.x += (dst->size.width - dstW) / 2;
        dst->size.width = dstW;
    } else {
        dst->origin.y += (dst->size.height - dstH) / 2;
        dst->size.height = dstH;
    }
}

- (void)screenSpace:(CGRect *)src toNormalizedDeviceCoords:(CGRect *)dst withDrawableWidth:(int)viewportWidth drawableHeight:(int)viewportHeight {
    dst->origin.x = ((float)src->origin.x / (viewportWidth / 2.0f)) - 1.0f;
    dst->origin.y = ((float)src->origin.y / (viewportHeight / 2.0f)) - 1.0f;
    dst->size.width = (float)src->size.width / (viewportWidth / 2.0f);
    dst->size.height = (float)src->size.height / (viewportHeight / 2.0f);
}

- (BOOL)updateVideoRegionSizeForFrame:(Frame *)frame toLayer:(CAMetalLayer *)layer {
    int drawableWidth = layer.drawableSize.width;
    int drawableHeight = layer.drawableSize.height;

    // Check if anything has changed since the last vertex buffer upload
    if (_VideoVertexBuffer && [frame width] == _lastFrameWidth && [frame height] == _lastFrameHeight && drawableWidth == _lastDrawableWidth &&
        drawableHeight == _lastDrawableHeight) {
        // Nothing to do
        return YES;
    }

    // Determine the correct scaled size for the video region
    CGRect src = CGRectMake(0.0, 0.0, [frame width], [frame height]);
    CGRect dst = CGRectMake(0.0, 0.0, drawableWidth, drawableHeight);
    [self scaleSource:&src toDest:&dst];

    // Convert screen space to normalized device coordinates
    CGRect renderRect;
    [self screenSpace:&dst toNormalizedDeviceCoords:&renderRect withDrawableWidth:drawableWidth drawableHeight:drawableHeight];

    struct Vertex verts[] = {
        {{renderRect.origin.x, renderRect.origin.y, 0.0f, 1.0f}, {0.0f, 1.0f}},
        {{renderRect.origin.x, renderRect.origin.y + renderRect.size.height, 0.0f, 1.0f}, {0.0f, 0}},
        {{renderRect.origin.x + renderRect.size.width, renderRect.origin.y, 0.0f, 1.0f}, {1.0f, 1.0f}},
        {{renderRect.origin.x + renderRect.size.width, renderRect.origin.y + renderRect.size.height, 0.0f, 1.0f}, {1.0f, 0}},
    };

    MTLResourceOptions bufferOptions = MTLResourceStorageModeShared;
    id<MTLBuffer> newVideoVertexBuffer = [_device newBufferWithBytes:verts length:sizeof(verts) options:bufferOptions];
    if (!newVideoVertexBuffer) {
        Log(LOG_E, @"Failed to create video vertex buffer");
        return NO;
    }
    
    // Replace old buffer with new one
    _VideoVertexBuffer = newVideoVertexBuffer;

    _lastFrameWidth = [frame width];
    _lastFrameHeight = [frame height];
    _lastDrawableWidth = drawableWidth;
    _lastDrawableHeight = drawableHeight;

    return YES;
}

- (void)releaseSupersededFrame:(Frame *)frame {
    if (!frame) {
        return;
    }
    if (frame.releaseBlock) {
        frame.releaseBlock();
        frame.releaseBlock = nil;
    }
    frame.metalPlanes = nil;
    frame.metalReadyEvent = nil;
    frame.metalReadyValue = 0;
}

- (void)renderFrame:(Frame *)frame toLayer:(CAMetalLayer *)layer {
    @autoreleasepool {
        BOOL submitted = NO;
        BOOL isMetalPlanes = NO;
        FrameMetalTextures frameTextures = { { NULL, NULL, NULL }, 0 };
        @try {
            if (self.isStopping) {
                Log(LOG_I, @"[MetalVideoRenderer] isStopping");
                return;
            }

            // Handle changes to the frame's colorspace from last time we rendered
            BOOL layerDidChange = NO;
            if (![self updateColorSpaceForFrame:frame toLayer:layer layerDidChange:&layerDidChange]) {
                return;
            }
            if (![self waitForPendingLayerConfig]) {
                return;
            }

            // Acquire the drawable before committing to frame-specific GPU setup so low-latency
            // rendering can immediately swap to any newer frame that arrived during the wait.
            id<CAMetalDrawable> drawable = [layer nextDrawable];
            if (!drawable) {
                Log(LOG_E, @"Failed to get nextDrawable");
                return;
            }
            if (self.isStopping) {
                Log(LOG_I, @"[MetalVideoRenderer] isStopping after nextDrawable");
                return;
            }

            FrameQueue *frameQueue = [FrameQueue sharedInstance];
            if (_framePacingMode == FramePacingModeOff || frameQueue.latestFrameOnly) {
                Frame *newerFrame = nil;
                while (!self.isStopping) {
                    Frame *candidate = [frameQueue dequeue];
                    if (!candidate) {
                        break;
                    }
                    if (newerFrame) {
                        [self releaseSupersededFrame:newerFrame];
                    }
                    newerFrame = candidate;
                }
                if (self.isStopping) {
                    [self releaseSupersededFrame:newerFrame];
                    return;
                }
                if (newerFrame) {
                    [self releaseSupersededFrame:frame];
                    frame = newerFrame;
                    BOOL newerLayerDidChange = NO;
                    if (![self updateColorSpaceForFrame:frame toLayer:layer layerDidChange:&newerLayerDidChange]) {
                        return;
                    }
                    if (newerLayerDidChange) {
                        layerDidChange = YES;
                        if (![self waitForPendingLayerConfig]) {
                            return;
                        }
                        if (_requestedLayerPixelFormat != drawable.texture.pixelFormat) {
                            drawable = nil;
                            drawable = [layer nextDrawable];
                            if (!drawable || self.isStopping) {
                                return;
                            }
                        }
                    }
                }
            }

            // Handle changes to the video size or drawable size
            if (![self updateVideoRegionSizeForFrame:frame toLayer:layer]) {
                return;
            }

            FQLog(LOG_I, @"[%d / %.3f ms] Metal frame rendering", frame.frameNumber, frame.pts);

            isMetalPlanes = (frame.metalPlanes.count == 3);
            CVPixelBufferRef imageBuffer = NULL;
            size_t planes = 0;
            OSType pixelFormatType = 0;
            BOOL isPackedFormat = NO;

            if (!isMetalPlanes) {
                imageBuffer = frame.imageBuffer;
                if (!imageBuffer) {
                    Log(LOG_W, @"Frame imageBuffer is NULL, skipping render");
                    return;
                }

                planes = CVPixelBufferGetPlaneCount(imageBuffer);
                pixelFormatType = CVPixelBufferGetPixelFormatType(imageBuffer);
                isPackedFormat = (pixelFormatType == kCVPixelFormatType_32BGRA ||
                                  pixelFormatType == kCVPixelFormatType_32ARGB);
                if (isPackedFormat) {
                    planes = 1;
                }

                assert(planes <= MAX_VIDEO_PLANES);
            }

            if (layerDidChange && frame.frameNumber > 1) {
                Log(LOG_I, @"Metal frame changed layer's colorspace and/or pixel format");
            }

            // Get the framebuffer pixel format for pipeline creation
            MTLPixelFormat framebufferPixelFormat = drawable.texture.pixelFormat;
            id<MTLRenderPipelineState> activePipelineState = nil;

            if (isMetalPlanes) {
                BOOL useLinear = (framebufferPixelFormat == MTLPixelFormatRGBA16Float && _usingLinearEDR);
                BOOL is10Bit = frame.metalIs10Bit;
                activePipelineState = [self pyrowavePipelineForPixelFormat:framebufferPixelFormat
                                                                  useLinear:useLinear
                                                                    is10Bit:is10Bit];
                if (!activePipelineState) {
                    return;
                }
            } else {
                // Check if we need to recreate pipeline state due to pixel format change
                if (!_videoPipelineState[planes] || _videoPipelinePixelFormat[planes] != framebufferPixelFormat) {
                    if (_videoPipelineState[planes]) {
                        Log(LOG_I, @"Recreating pipeline state for %zu planes due to pixel format change: %lu -> %lu",
                            planes, (unsigned long)_videoPipelinePixelFormat[planes], (unsigned long)framebufferPixelFormat);
                    }
                    MTLRenderPipelineDescriptor *pipelineDesc = [MTLRenderPipelineDescriptor new];
                    id<MTLLibrary> defaultLibrary = [self ensureShaderLibrary];
                    if (!_vsDrawFunction) {
                        _vsDrawFunction = [defaultLibrary newFunctionWithName:@"vs_draw"];
                    }

                    id<MTLFunction> vertexVsDraw = _vsDrawFunction;
                    id<MTLFunction> yuvToLinear = [defaultLibrary newFunctionWithName:@"yuvToLinear"];

                    BOOL is10BitInput = (pixelFormatType == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange ||
                                         pixelFormatType == kCVPixelFormatType_422YpCbCr10BiPlanarFullRange ||
                                         pixelFormatType == kCVPixelFormatType_444YpCbCr10BiPlanarFullRange ||
                                         pixelFormatType == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                                         pixelFormatType == kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange ||
                                         pixelFormatType == kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange);

                    NSString *fragmentShaderName;
                    if (isPackedFormat) {
                        fragmentShaderName = @"ps_draw_bgra";
                    } else if (planes == 2) {
                        fragmentShaderName = is10BitInput ? @"ps_draw_biplanar_10bit" : @"ps_draw_biplanar_8bit";
                    } else {
                        fragmentShaderName = is10BitInput ? @"ps_draw_triplanar_10bit" : @"ps_draw_triplanar_8bit";
                    }

                    pipelineDesc.colorAttachments[0].pixelFormat = framebufferPixelFormat;
                    pipelineDesc.vertexBuffers[0].mutability = MTLMutabilityImmutable;

                    if (framebufferPixelFormat == MTLPixelFormatRGBA16Float) {
                        pipelineDesc.vertexFunction = vertexVsDraw;
                        pipelineDesc.fragmentFunction = yuvToLinear;
                    } else {
                        pipelineDesc.vertexFunction = vertexVsDraw;
                        pipelineDesc.fragmentFunction = [defaultLibrary newFunctionWithName:fragmentShaderName];
                    }

                    NSError *error = nil;
                    _videoPipelineState[planes] = [_device newRenderPipelineStateWithDescriptor:pipelineDesc error:&error];
                    if (!_videoPipelineState[planes]) {
                        Log(LOG_E, @"Failed to create video pipeline state: %@", error);
                        return;
                    }

                    _videoPipelinePixelFormat[planes] = framebufferPixelFormat;
                }
                activePipelineState = _videoPipelineState[planes];

                if (isPackedFormat) {
                    CFTypeRef ioSurface = CVPixelBufferGetIOSurface(imageBuffer);
                    if (!ioSurface) {
                        Log(LOG_E, @"CVPixelBuffer does not have IOSurface backing - cannot create Metal texture");
                        return;
                    }

                    CVReturn err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                             _textureCache,
                                                                             imageBuffer,
                                                                             NULL,
                                                                             MTLPixelFormatBGRA8Unorm,
                                                                             CVPixelBufferGetWidth(imageBuffer),
                                                                             CVPixelBufferGetHeight(imageBuffer),
                                                                             0,
                                                                             &frameTextures.refs[0]);
                    if (err != kCVReturnSuccess) {
                        Log(LOG_E, @"CVMetalTextureCacheCreateTextureFromImage() failed for BGRA: %d", err);
                        return;
                    }
                    frameTextures.count = 1;
                } else {
                    size_t actualPlanes = CVPixelBufferGetPlaneCount(imageBuffer);
                    for (size_t i = 0; i < actualPlanes; i++) {
                        MTLPixelFormat fmt;

                        switch (CVPixelBufferGetPixelFormatType(imageBuffer)) {
                            case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
                            case kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange:
                            case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
                            case kCVPixelFormatType_444YpCbCr8BiPlanarFullRange:
                                fmt = (i == 0) ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm;
                                break;

                            case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange:
                            case kCVPixelFormatType_422YpCbCr10BiPlanarFullRange:
                            case kCVPixelFormatType_444YpCbCr10BiPlanarFullRange:
                            case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange:
                            case kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange:
                            case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange:
                                fmt = (i == 0) ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm;
                                break;

                            default:
                                Log(LOG_E, @"Unknown pixel format: 0x%08x", (unsigned int)CVPixelBufferGetPixelFormatType(imageBuffer));
                                return;
                        }

                        CVReturn err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                                 _textureCache,
                                                                                 imageBuffer,
                                                                                 NULL,
                                                                                 fmt,
                                                                                 CVPixelBufferGetWidthOfPlane(imageBuffer, i),
                                                                                 CVPixelBufferGetHeightOfPlane(imageBuffer, i),
                                                                                 i,
                                                                                 &frameTextures.refs[i]);
                        if (err != kCVReturnSuccess) {
                            Log(LOG_E, @"CVMetalTextureCacheCreateTextureFromImage() failed: %d", err);
                            return;
                        }
                        frameTextures.count = i + 1;
                    }
                }
            }

            _renderPassDescriptor.colorAttachments[0].texture = drawable.texture;

            id<MTLCommandBuffer> commandBuffer = [_commandQueue commandBuffer];
            if (!commandBuffer) {
                Log(LOG_E, @"Failed to create Metal command buffer");
                return;
            }
            if (isMetalPlanes && frame.metalReadyEvent && frame.metalReadyValue > 0 &&
                frame.metalReadyEvent.signaledValue < frame.metalReadyValue) {
                [commandBuffer encodeWaitForEvent:frame.metalReadyEvent value:frame.metalReadyValue];
            }
            id<MTLRenderCommandEncoder> renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:_renderPassDescriptor];
            if (!renderEncoder) {
                Log(LOG_E, @"Failed to create Metal render encoder");
                return;
            }

            [renderEncoder setRenderPipelineState:activePipelineState];

            if (isMetalPlanes) {
                for (NSUInteger i = 0; i < 3; i++) {
                    [renderEncoder setFragmentTexture:frame.metalPlanes[i] atIndex:i];
                }
            } else if (isPackedFormat) {
                // For packed formats, we only have one texture
                [renderEncoder setFragmentTexture:CVMetalTextureGetTexture(frameTextures.refs[0]) atIndex:0];
            } else {
                // For planar formats, set multiple textures
                size_t actualPlanes = CVPixelBufferGetPlaneCount(imageBuffer);
                for (size_t i = 0; i < actualPlanes; i++) {
                    [renderEncoder setFragmentTexture:CVMetalTextureGetTexture(frameTextures.refs[i]) atIndex:i];
                }
            }

            [renderEncoder setVertexBuffer:_VideoVertexBuffer offset:0 atIndex:0];

            // Only set CSC params buffer for YUV formats that need color space conversion
            if (!isPackedFormat) {
                [renderEncoder setFragmentBuffer:_CscParamsBuffer offset:0 atIndex:0];
            }
#if !TARGET_OS_TV
            if (framebufferPixelFormat == MTLPixelFormatRGBA16Float) {
                // Shaders-Linear.metal (yuvToLinearTriplanar) does not read edrHeadroom,
                // so avoid per-frame UIKit screen/lock queries on the PyroWave path.
                if (!isMetalPlanes) {
                    [self pollCurrentEDRHeadroom];
                }
                [renderEncoder setFragmentBytes:&_currentEDRHeadroom length:sizeof(float) atIndex:1];
            }
#endif
            [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [renderEncoder endEncoding];

            __block MetalVideoRenderer *strongSelf = self;
#if !TARGET_OS_SIMULATOR
            [drawable addPresentedHandler:^(id<MTLDrawable> d) {
                if (strongSelf.lastPresented > 0.0f) {
                    CFTimeInterval frametime = d.presentedTime - strongSelf.lastPresented;
                    [[ImGuiPlots sharedInstance] observeFloat:PLOT_FRAMETIME value:(frametime * 1000.0)];
                }
                strongSelf.lastPresented = d.presentedTime;
            }];
#endif

            // signal semaphore, compute GPU time average, and clear textures
            __block FrameMetalTextures blockTextures = frameTextures;
            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                (void)frame;
                [strongSelf releaseFrameSlot];

                const CFTimeInterval GPUTime = cb.GPUEndTime - cb.GPUStartTime;
                if (GPUTime > 0.0 && GPUTime < 1.0) {
                    const double alpha = 0.25f;
                    strongSelf.averageGPUTime = (GPUTime * alpha) + (strongSelf.averageGPUTime * (1.0 - alpha));
                }

                // Free textures after completion of rendering
                for (size_t i = 0; i < blockTextures.count; i++) {
                    if (blockTextures.refs[i]) {
                        CFRelease(blockTextures.refs[i]);
                        blockTextures.refs[i] = NULL;
                    }
                }

                if (blockTextures.count > 0 && strongSelf->_textureCache) {
                    CVMetalTextureCacheFlush(strongSelf->_textureCache, 0);
                }
            }];

#if TARGET_OS_SIMULATOR
            [commandBuffer presentDrawable:drawable];
#else
            if (_framePacingMode == FramePacingModeOff) {
                [commandBuffer presentDrawable:drawable];
            } else {
                // present for a minimum duration for best frame pacing
                [commandBuffer presentDrawable:drawable afterMinimumDuration:1.0f / _framerate];
            }
#endif

            submitted = YES;
            [commandBuffer commit];
        } @finally {
            if (!submitted) {
                for (int i = 0; i < MAX_VIDEO_PLANES; i++) {
                    if (frameTextures.refs[i]) {
                        CFRelease(frameTextures.refs[i]);
                        frameTextures.refs[i] = NULL;
                    }
                }
                [self releaseFrameSlot];
            }
        }
    }
}

- (void)releaseFrameSlot {
    int current = atomic_load_explicit(&_acquiredSlots, memory_order_acquire);
    while (current > 0) {
        if (atomic_compare_exchange_weak_explicit(&_acquiredSlots, &current, current - 1,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            if (_inFlightSemaphore != nil) {
                dispatch_semaphore_signal(_inFlightSemaphore);
            }
            return;
        }
    }
}

- (BOOL)waitToRenderTo:(nonnull CAMetalLayer *)layer {
    // Wait to ensure only `MaxFramesInFlight` number of frames are getting processed
    // by any stage in the Metal pipeline (CPU, GPU, Metal, Drivers, etc.).
    if (self.isStopping) {
        return NO;
    }

    dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.1f * NSEC_PER_SEC));  // 100ms
    if (dispatch_semaphore_wait(_inFlightSemaphore, timeout) != 0) {
        Log(LOG_W, @"Timed out waiting for in-flight frame buffer.");
        return NO;
    }

    atomic_fetch_add_explicit(&_acquiredSlots, 1, memory_order_acq_rel);
    return YES;
}

- (void)shutdown {
    @synchronized ([MetalVideoRenderer class]) {
        if (sActiveRenderer == self) {
            sActiveRenderer = nil;
        }
    }
    atomic_store_explicit(&_isShutDown, true, memory_order_release);
    if (!self.isStopping) {
        self.isStopping = YES;
        Log(LOG_I, @"[MetalVideoRenderer] shutdown");
        
        // Flush texture cache to free memory
        if (_textureCache) {
            CVMetalTextureCacheFlush(_textureCache, 0);
        }
        
        // Clear pipeline states
        for (int i = 0; i < MAX_VIDEO_PLANES; i++) {
            if (_videoPipelineState[i]) {
                _videoPipelineState[i] = nil;
            }
            _videoPipelinePixelFormat[i] = MTLPixelFormatInvalid;
        }
        for (NSUInteger i = 0; i < MAX_PYROWAVE_PIPELINES; i++) {
            _pyrowavePipelineStates[i] = nil;
            _pyrowavePipelineFormats[i] = MTLPixelFormatInvalid;
        }
        _pyrowavePipelineCount = 0;
    } else if (_layerConfigCondition) {
        [_layerConfigCondition lock];
        [_layerConfigCondition broadcast];
        [_layerConfigCondition unlock];
    }
}

/// Responds to the drawable's size or orientation changes.
- (void)drawableResize:(CGSize)drawableSize {
    [self resize:drawableSize];
}

- (void)resize:(CGSize)size {
}

+ (NSString *)currentColorSpace {
    @synchronized ([MetalVideoRenderer class]) {
        return __currentColorSpace;
    }
}

+ (nullable id<MTLCommandQueue>)activeCommandQueue {
    @synchronized ([MetalVideoRenderer class]) {
        MetalVideoRenderer *renderer = sActiveRenderer;
        return renderer ? renderer.commandQueue : nil;
    }
}

@end
