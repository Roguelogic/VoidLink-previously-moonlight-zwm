//
//  VideoDecoderRenderer.m
//  Moonlight
//
//  Created by Cameron Gutman on 10/18/14.
//  Copyright (c) 2014 Moonlight Stream. All rights reserved.
//
//  Modified by True砖家 since 2026.2
//  Copyright © 2026 True砖家 @ Bilibili. All rights reserved.
//


@import AVFoundation;
@import VideoToolbox;

#import "AppDelegate.h"
#import "TemporaryHost.h"
#import "TemporaryApp.h"
#import "VideoDecoderRenderer.h"
#import "FrameQueue.h"
#import "StreamView.h"
#import "Plot.h"
#import "PlatformThreads.h"
#import "MetalViewController.h"
#import "MetalVideoRenderer.h"
#import "PyroWaveDecoder.h"
#import "ImGuiPlots.h"
#import "VoidLink-Swift.h"

#include <pyrowave_metal.h>

#include <libavcodec/avcodec.h>
#include <libavcodec/cbs.h>
#include <libavcodec/cbs_av1.h>
#include <libavformat/avio.h>
#include <libavutil/mem.h>
#include <mach/mach_time.h>
#include <math.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <string.h>

static void freeDetachedAllocBlock(void *refCon, void *doomedMemoryBlock, size_t sizeInBytes) {
    (void)doomedMemoryBlock;
    (void)sizeInBytes;
    free(refCon);
}

static inline void vlInvokeFreeBlock(VLDecodeBufferFreeBlock freeBlock, void *freeRefCon, void *data, int length) {
    if (freeBlock != NULL) {
        freeBlock(freeRefCon, data, (size_t)(length > 0 ? length : 0));
    }
}

static OSStatus vlCreateOwnedBlockBuffer(unsigned char *data,
                                         size_t blockLength,
                                         size_t offsetToData,
                                         size_t dataLength,
                                         VLDecodeBufferFreeBlock freeBlock,
                                         void *freeRefCon,
                                         CMBlockBufferRef *outBlockBuffer) {
    if (freeBlock != NULL) {
        CMBlockBufferCustomBlockSource customBlockSource = {
            .version = kCMBlockBufferCustomBlockSourceVersion,
            .AllocateBlock = NULL,
            .FreeBlock = freeBlock,
            .refCon = freeRefCon,
        };
        return CMBlockBufferCreateWithMemoryBlock(NULL,
                                                  data,
                                                  blockLength,
                                                  NULL,
                                                  &customBlockSource,
                                                  offsetToData,
                                                  dataLength,
                                                  0,
                                                  outBlockBuffer);
    }
    return CMBlockBufferCreateWithMemoryBlock(NULL,
                                              data,
                                              blockLength,
                                              kCFAllocatorNull,
                                              NULL,
                                              offsetToData,
                                              dataLength,
                                              0,
                                              outBlockBuffer);
}

typedef struct {
    int startCodeOffset;
    int payloadOffset;
    int payloadLength;
    uint8_t startCodeLen;
} VLNaluSpan;

// Finds the next 0x00 0x00 0x01 start-code prefix in data[0..length) whose 0x01 byte
// is at index >= searchPos (requires searchPos >= 2). Uses NEON-accelerated memchr.
static inline int vlFindNextStartCodeOneByte(const uint8_t *data, int length, int searchPos) {
    while (searchPos < length) {
        const uint8_t *hit = (const uint8_t *)memchr(data + searchPos, 0x01, (size_t)(length - searchPos));
        if (hit == NULL) {
            return -1;
        }
        int oneIdx = (int)(hit - data);
        if (data[oneIdx - 1] == 0 && data[oneIdx - 2] == 0) {
            return oneIdx;
        }
        searchPos = oneIdx + 3;
    }
    return -1;
}

static inline BOOL vlIsParameterSetNalu(int videoFormat, uint8_t firstPayloadByte) {
    if (videoFormat & VIDEO_FORMAT_MASK_H264) {
        uint8_t nalType = firstPayloadByte & 0x1F;
        return (nalType == 7 || nalType == 8); // SPS, PPS
    }
    if (videoFormat & VIDEO_FORMAT_MASK_H265) {
        uint8_t nalType = (firstPayloadByte >> 1) & 0x3F;
        return (nalType == 32 || nalType == 33 || nalType == 34); // VPS, SPS, PPS
    }
    return NO;
}

static void invalidateDecompressionSessionAsync(VTDecompressionSessionRef session) {
    if (session == NULL) {
        return;
    }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        VTDecompressionSessionInvalidate(session);
        CFRelease(session);
    });
}

// Define for extra logging related to frame pacing
//#define DISPLAYLINK_VERBOSE

static BOOL kEnableFrameInterpolation = false;
static __weak VideoDecoderRenderer *sActiveRenderer = nil;

// Private libavformat API for writing the AV1 Codec Configuration Box
extern int ff_isom_write_av1c(AVIOContext *pb, const uint8_t *buf, int size,
                              int write_seq_header);

@interface VideoDecoderRenderer ()
- (void)startOrRestartFrameInterpolation;
- (void)stopFrameInterpolation;
- (NSInteger)displayLinkFrameRateForInterpolationEnabled:(BOOL)enabled;
- (void)restartDisplayLinkForInterpolationEnabled:(BOOL)enabled;
- (void)_recoverAVSBDisplayLayerAndRequestIdr:(BOOL)force;
// - (void)logColorMetadataForFrameIfNeeded:(Frame *)frame;
@end

@implementation VideoDecoderRenderer {
    dispatch_queue_t _vtq;
    os_unfair_lock _metricsLock;
    StreamView* _view;
    __weak id<ConnectionCallbacks> _callbacks;
    float _streamAspectRatio; // Main-thread layout state; never read by VideoRecv.
    float _decodedAspectRatio; // VideoRecv-owned last announced stream ratio.

    AVSampleBufferDisplayLayer* _displayLayer;
    NSObject *_displayLayerLock;
    BOOL _displayLayerObserversRegistered;
    atomic_bool _avsbNeedsRecovery;
    atomic_bool _avsbAwaitingIdr;
    atomic_bool _avsbResetDecoderOnNextIdr;
    CFTimeInterval _avsbLastIdrRequestTime;
    int _videoFormat;
    int _videoWidth;
    int _videoHeight;
    int _frameRate;
    BOOL _fullRange;
    BOOL _request10BitCodec;
    BOOL _proresFormatHdr;
    BOOL _firstFrameShown;
    atomic_uint_fast32_t _hdrMetadataVersion;
    uint32_t _proresFormatMetadataVersion;
    CFTimeInterval _lastHostFramePts;

    NSMutableArray *_parameterSetBuffers;
    NSData *_masteringDisplayColorVolume;
    NSData *_contentLightLevelInfo;
    CMVideoFormatDescriptionRef _formatDesc; // Owned exclusively by VideoRecv until dealloc.
    CMVideoFormatDescriptionRef _formatDescImageBuffer; // Confined to _vtq until dealloc.
    VTDecompressionSessionRef _decompressionSession;
    atomic_uint_fast64_t _decompressionSessionGeneration;
    atomic_bool _decompressionSessionNeedsReset;
    atomic_bool _decompressionSessionInvalidated;
    FrameInterpolator *_frameInterpolator;
    BOOL _frameInterpolationPaused;
    BOOL _loggedSourceFrameColorMetadata;
    BOOL _loggedInterpolatedFrameColorMetadata;
    atomic_uint_fast64_t _renderedInterpolatedFrameCount;

    CADisplayLink *_displayLink;
    NSInteger _maxRefreshRate;
    RenderingBackend _renderingBackend;
    PyroWaveDecoder *_pyrowaveDecoder;

    FramePacingMode _framePacingMode;
    bool _enableTimebase;
    bool _asyncFrameDequeue;

    // Cached UIApplication background state. UIKit's applicationState must only be
    // read on the main thread, but the decode path needs it on the VTDecoder queue.
    // Updated on the main thread via notifications; a stale read here is harmless
    // (it only gates metrics collection).
    volatile BOOL _appInBackground;
        
    // CMTime playTime;
    // NSTimeInterval previousLinkTime;
}

+ (void)setFrameInterpolationEnabled:(bool)enabled {
    kEnableFrameInterpolation = enabled;
}

+ (void)startOrRestartFrameInterpolation {
    kEnableFrameInterpolation = true;

    VideoDecoderRenderer *renderer;
    @synchronized(self) {
        renderer = sActiveRenderer;
    }
    [renderer startOrRestartFrameInterpolation];
}

+ (void)stopFrameInterpolation {
    kEnableFrameInterpolation = false;

    VideoDecoderRenderer *renderer;
    @synchronized(self) {
        renderer = sActiveRenderer;
    }
    [renderer stopFrameInterpolation];
}

// Must be called while holding @synchronized(_displayLayerLock).
- (BOOL)_displayLayerNeedsFlushLocked
{
    if (_displayLayer == nil) {
        return NO;
    }
    if (@available(iOS 17.0, tvOS 17.0, *)) {
        AVSampleBufferVideoRenderer *renderer = _displayLayer.sampleBufferRenderer;
        return renderer.status == AVQueuedSampleBufferRenderingStatusFailed || renderer.requiresFlushToResumeDecoding;
    }
    if (_displayLayer.status == AVQueuedSampleBufferRenderingStatusFailed) {
        return YES;
    }
    if (@available(iOS 14.0, tvOS 14.0, *)) {
        if (_displayLayer.requiresFlushToResumeDecoding) {
            return YES;
        }
    }
    return NO;
}

// Must be called while holding @synchronized(_displayLayerLock).
- (void)_flushDisplayLayerLocked:(BOOL)removeImage
{
    if (_displayLayer == nil) {
        return;
    }
    if (@available(iOS 17.0, tvOS 17.0, *)) {
        AVSampleBufferVideoRenderer *renderer = _displayLayer.sampleBufferRenderer;
        if (removeImage) {
            [renderer flushWithRemovalOfDisplayedImage:YES completionHandler:nil];
        } else {
            [renderer flush];
        }
        return;
    }
    if (removeImage) {
        [_displayLayer flushAndRemoveImage];
    } else {
        [_displayLayer flush];
    }
}

// Must be called while holding @synchronized(_displayLayerLock).
- (void)_enqueueSampleBufferLocked:(CMSampleBufferRef)sampleBuffer
{
    if (_displayLayer == nil || sampleBuffer == NULL) {
        return;
    }
    if (@available(iOS 17.0, tvOS 17.0, *)) {
        [_displayLayer.sampleBufferRenderer enqueueSampleBuffer:sampleBuffer];
        return;
    }
    [_displayLayer enqueueSampleBuffer:sampleBuffer];
}

// Must be called while holding @synchronized(_displayLayerLock).
- (NSError *)_displayLayerErrorLocked
{
    if (_displayLayer == nil) {
        return nil;
    }
    if (@available(iOS 17.0, tvOS 17.0, *)) {
        return _displayLayer.sampleBufferRenderer.error;
    }
    return _displayLayer.error;
}

- (void)handleDisplayLayerDecodeFailure:(NSNotification *)notification
{
    NSError *error = nil;
    if (@available(iOS 17.0, tvOS 17.0, *)) {
        error = notification.userInfo[AVSampleBufferVideoRendererDidFailToDecodeNotificationErrorKey];
    } else {
        error = notification.userInfo[AVSampleBufferDisplayLayerFailedToDecodeNotificationErrorKey];
    }
    Log(LOG_E, @"AVSB display layer failed to decode: %@", error);
    atomic_store_explicit(&_avsbNeedsRecovery, true, memory_order_release);
}

- (void)handleDisplayLayerRequiresFlush:(NSNotification *)notification
{
    (void)notification;
    BOOL needsFlush = NO;
    @synchronized(_displayLayerLock) {
        needsFlush = [self _displayLayerNeedsFlushLocked];
    }
    if (needsFlush) {
        Log(LOG_W, @"AVSB display layer requires flush to resume decoding");
        atomic_store_explicit(&_avsbNeedsRecovery, true, memory_order_release);
    }
}

- (void)sceneWillEnterForeground:(NSNotification *)notification API_AVAILABLE(ios(13.0), tvos(13.0))
{
    UIWindowScene *viewScene = self->_view.window.windowScene;
    if (viewScene != nil && notification.object == viewScene) {
        _appInBackground = NO;
    }
}

- (void)sceneDidActivate:(NSNotification *)notification API_AVAILABLE(ios(13.0), tvos(13.0))
{
    UIWindowScene *viewScene = self->_view.window.windowScene;
    if (viewScene != nil && notification.object == viewScene) {
        _appInBackground = NO;
        if (_renderingBackend == RENDER_AVSB) {
            [self _recoverAVSBDisplayLayerAndRequestIdr:NO];
        }
    }
}

- (void)_removeDisplayLayerIfPresent
{
    dispatch_block_t removeBlock = ^{
        @synchronized(self->_displayLayerLock) {
            if (self->_displayLayer == nil) {
                return;
            }
            if (self->_displayLayerObserversRegistered) {
                NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
                if (@available(iOS 17.0, tvOS 17.0, *)) {
                    AVSampleBufferVideoRenderer *videoRenderer = self->_displayLayer.sampleBufferRenderer;
                    [nc removeObserver:self
                                  name:AVSampleBufferVideoRendererDidFailToDecodeNotification
                                object:videoRenderer];
                    [nc removeObserver:self
                                  name:AVSampleBufferVideoRendererRequiresFlushToResumeDecodingDidChangeNotification
                                object:videoRenderer];
                } else {
                    [nc removeObserver:self
                                  name:AVSampleBufferDisplayLayerFailedToDecodeNotification
                                object:self->_displayLayer];
                    if (@available(iOS 14.0, tvOS 14.0, *)) {
                        [nc removeObserver:self
                                      name:AVSampleBufferDisplayLayerRequiresFlushToResumeDecodingDidChangeNotification
                                    object:self->_displayLayer];
                    }
                }
                self->_displayLayerObserversRegistered = NO;
            }
            [self->_displayLayer removeFromSuperlayer];
            self->_displayLayer = nil;
        }
    };
    if ([NSThread isMainThread]) {
        removeBlock();
    } else {
        dispatch_async(dispatch_get_main_queue(), removeBlock);
    }
}

- (void)updateDisplayLayerLayout
{
    if (_renderingBackend != RENDER_AVSB) {
        return;
    }
    if (![NSThread isMainThread]) {
        dispatch_async(dispatch_get_main_queue(), ^{ [self updateDisplayLayerLayout]; });
        return;
    }
    if (_renderingBackend != RENDER_AVSB) {
        return;
    }
    @synchronized(_displayLayerLock) {
        if (_displayLayer == nil) {
            _displayLayer = [[AVSampleBufferDisplayLayer alloc] init];
            _displayLayer.backgroundColor = [UIColor blackColor].CGColor;
            _displayLayer.videoGravity = AVLayerVideoGravityResize;
            // Only the initial layer waits for its first IDR. Resizing a live stream
            // must not hide the picture or reset decoder resources.
            _displayLayer.hidden = YES;
            [_view.layer addSublayer:_displayLayer];
        }
        if (_displayLayer != nil && !_displayLayerObserversRegistered) {
            _displayLayerObserversRegistered = YES;
            NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
            if (@available(iOS 17.0, tvOS 17.0, *)) {
                AVSampleBufferVideoRenderer *videoRenderer = _displayLayer.sampleBufferRenderer;
                [nc addObserver:self
                       selector:@selector(handleDisplayLayerDecodeFailure:)
                           name:AVSampleBufferVideoRendererDidFailToDecodeNotification
                         object:videoRenderer];
                [nc addObserver:self
                       selector:@selector(handleDisplayLayerRequiresFlush:)
                           name:AVSampleBufferVideoRendererRequiresFlushToResumeDecodingDidChangeNotification
                         object:videoRenderer];
            } else {
                [nc addObserver:self
                       selector:@selector(handleDisplayLayerDecodeFailure:)
                           name:AVSampleBufferDisplayLayerFailedToDecodeNotification
                         object:_displayLayer];
                if (@available(iOS 14.0, tvOS 14.0, *)) {
                    [nc addObserver:self
                           selector:@selector(handleDisplayLayerRequiresFlush:)
                               name:AVSampleBufferDisplayLayerRequiresFlushToResumeDecodingDidChangeNotification
                             object:_displayLayer];
                }
            }
        }
    }

    float aspectRatioToUse = _streamAspectRatio;

    // Ensure the AVSampleBufferDisplayLayer is sized to preserve the aspect ratio
    // of the video stream. We used to use AVLayerVideoGravityResizeAspect, but that
    // respects the PAR encoded in the SPS which causes our computed video-relative
    // touch location to be wrong in StreamView if the aspect ratio of the host
    // desktop doesn't match the aspect ratio of the stream.
    CGSize videoSize;
    if (_view.bounds.size.width > _view.bounds.size.height * aspectRatioToUse) {
        videoSize = CGSizeMake(_view.bounds.size.height * aspectRatioToUse, _view.bounds.size.height);
    } else {
        videoSize = CGSizeMake(_view.bounds.size.width, _view.bounds.size.width / aspectRatioToUse);
    }

    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    _displayLayer.position = CGPointMake(CGRectGetMidX(_view.bounds), CGRectGetMidY(_view.bounds));
    _displayLayer.bounds = CGRectMake(0, 0, videoSize.width, videoSize.height);
    [CATransaction commit];
}

- (id)initWithView:(UIView* )view callbacks:(id<ConnectionCallbacks>)callbacks streamAspectRatio:(float)aspectRatio
{
    NSLog(@"initializing video decoder %f", CACurrentMediaTime());
    self = [super init];
    
    appDidEnterBackgroundWithoutPip = false;
    PublicUtils.appDidEnterBackground = false;
    
    _metricsLock = OS_UNFAIR_LOCK_INIT;
    _displayLayerLock = [[NSObject alloc] init];
    _displayLayerObserversRegistered = NO;
    atomic_init(&_avsbNeedsRecovery, false);
    atomic_init(&_avsbAwaitingIdr, false);
    atomic_init(&_avsbResetDecoderOnNextIdr, false);
    _avsbLastIdrRequestTime = 0.0;

    // Video decoder needs to run at the highest priority since DisplayLink waits on it
    _vtq = dispatch_queue_create("com.moonlight.VideoDecoderRenderer.VTDecoder",
                                 dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));

    _view = (StreamView*) view;
    _callbacks = callbacks;
    _streamAspectRatio = aspectRatio;
    _decodedAspectRatio = aspectRatio;
    _maxRefreshRate = [[PublicUtils screenForView:view] maximumFramesPerSecond];
    _parameterSetBuffers = [[NSMutableArray alloc] init];
    atomic_init(&_decompressionSessionGeneration, 0);
    atomic_init(&_decompressionSessionNeedsReset, false);
    atomic_init(&_decompressionSessionInvalidated, false);
    atomic_init(&_renderedInterpolatedFrameCount, 0);

    DataManager* dataMan = [[DataManager alloc] init];
    TemporarySettings* tempSettings = [dataMan getSettings];
    BOOL forceMetal = (tempSettings.preferredCodec == TemporarySettingsCodecPreferencePyrowave && [PyroWaveDecoder isSupported]);
    _renderingBackend = ([tempSettings.renderingBackend integerValue] == RENDER_AVSB && !forceMetal) ? RENDER_AVSB : RENDER_METAL;

    _framePacingMode = tempSettings.framePacingMode.integerValue;
    _asyncFrameDequeue = tempSettings.asyncFrameDequeue;
    NSLog(@"_asyncFrameDequeue %d", _asyncFrameDequeue);
    _enableTimebase = false;
    _queueSize = kEnableFrameInterpolation ? 8 : tempSettings.frameQueueSize.intValue;
    _needRequeuing = _queueSize>0;

    _frameQueue = [FrameQueue sharedInstance];
    [_frameQueue startForOwner:self];
    [_frameQueue setHighWaterMark:MAX(1, _queueSize)];

    if (_renderingBackend == RENDER_AVSB) {
        [self updateDisplayLayerLayout];
    }
    // NSTimeInterval interval = 1.0/tempSettings.framerate.intValue;

    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(updateDisplayLayerLayout)
                                                 name:@"ScreenChanged"
                                               object:nil];

    @synchronized([VideoDecoderRenderer class]) {
        sActiveRenderer = self;
    }

    // Renderer init runs on the main thread, so reading applicationState here is legal.
    // The decode queue reads the cached flag instead (UIKit forbids off-main reads).
    _appInBackground = ([UIApplication sharedApplication].applicationState == UIApplicationStateBackground);
    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(appDidEnterBackground)
                                                 name:UIApplicationDidEnterBackgroundNotification
                                               object:nil];
    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(appWillEnterForeground)
                                                 name:UIApplicationWillEnterForegroundNotification
                                               object:nil];
    if (@available(iOS 13.0, tvOS 13.0, *)) {
        [[NSNotificationCenter defaultCenter] addObserver:self
                                                 selector:@selector(sceneWillEnterForeground:)
                                                     name:UISceneWillEnterForegroundNotification
                                                   object:nil];
        [[NSNotificationCenter defaultCenter] addObserver:self
                                                 selector:@selector(sceneDidActivate:)
                                                     name:UISceneDidActivateNotification
                                                   object:nil];
    }

    return self;
}

- (NSInteger)displayLinkFrameRateForInterpolationEnabled:(BOOL)enabled {
    NSInteger multiplier = enabled ? 2 : 1;
    return MIN(self->_frameRate * multiplier, self->_maxRefreshRate);
}

- (void)restartDisplayLinkForInterpolationEnabled:(BOOL)enabled {
    dispatch_block_t restartBlock = ^{
        if (self->_renderingBackend != RENDER_AVSB || self->_displayLink == nil) {
            return;
        }

        NSInteger targetFrameRate = [self displayLinkFrameRateForInterpolationEnabled:enabled];
        BOOL shouldRemainPaused = appDidEnterBackgroundWithoutPip;
        self->_displayLink.paused = YES;
        if (@available(iOS 15.0, tvOS 15.0, *)) {
            self->_displayLink.preferredFrameRateRange = CAFrameRateRangeMake(targetFrameRate, targetFrameRate, targetFrameRate);
        }
        else {
            self->_displayLink.preferredFramesPerSecond = targetFrameRate;
        }
        self->_displayLink.paused = shouldRemainPaused;
        Log(LOG_I, @"Display link restarted at %ld FPS (interpolation %@)",
            (long)targetFrameRate, enabled ? @"enabled" : @"disabled");
    };

    if ([NSThread isMainThread]) {
        restartBlock();
    }
    else {
        dispatch_async(dispatch_get_main_queue(), restartBlock);
    }
}

- (VTDecompressionSessionRef)_detachDecompressionSessionLocked {
    atomic_store_explicit(&_decompressionSessionNeedsReset, false, memory_order_release);
    atomic_store_explicit(&_decompressionSessionInvalidated, false, memory_order_release);
    atomic_fetch_add_explicit(&_decompressionSessionGeneration, 1, memory_order_acq_rel);
    VTDecompressionSessionRef oldSession = self->_decompressionSession;
    self->_decompressionSession = NULL;
    return oldSession;
}

- (void)invalidateDecompressionSession {
    VTDecompressionSessionRef oldSession = NULL;
    @synchronized(self) {
        oldSession = [self _detachDecompressionSessionLocked];
    }
    invalidateDecompressionSessionAsync(oldSession);
}

- (void)startOrRestartFrameInterpolation {
    if (self->_displayLink == nil || self->_renderingBackend != RENDER_AVSB) {
        return;
    }

    DataManager *dataMan = [[DataManager alloc] init];
    TemporarySettings *settings = [dataMan getSettings];
    NSInteger maximumDimension = settings.interpolationMaximumDimension.integerValue;
    NSInteger maximumPixelCount = settings.interpolationMaximumPixelCount.integerValue;

    dispatch_async(self->_vtq, ^{
        FrameInterpolator *oldInterpolator = self->_frameInterpolator;
        self->_frameInterpolator = [[FrameInterpolator alloc]
            initWithMaximumDimension:maximumDimension
            maximumPixelCount:maximumPixelCount];
        self->_frameInterpolator.isEnabled = YES;
        self->_frameInterpolationPaused = NO;
        [oldInterpolator reset];

        self->_queueSize = 8;
        self->_needRequeuing = YES;
        [self->_frameQueue setHighWaterMark:self->_queueSize];
        [self->_frameQueue clear];
        [self invalidateDecompressionSession];
        [self restartDisplayLinkForInterpolationEnabled:YES];
        LiRequestIdrFrame();

        Log(LOG_I, @"Frame interpolation started or restarted with limits %ld / %ld pixels",
            (long)maximumDimension, (long)maximumPixelCount);
    });
}

- (void)stopFrameInterpolation {
    if (self->_displayLink == nil || self->_renderingBackend != RENDER_AVSB) {
        return;
    }

    DataManager *dataMan = [[DataManager alloc] init];
    TemporarySettings *settings = [dataMan getSettings];
    NSInteger normalQueueSize = settings.frameQueueSize.integerValue;

    dispatch_async(self->_vtq, ^{
        FrameInterpolator *oldInterpolator = self->_frameInterpolator;
        self->_frameInterpolator = nil;
        self->_frameInterpolationPaused = NO;
        [oldInterpolator reset];

        self->_queueSize = (int32_t)normalQueueSize;
        self->_needRequeuing = self->_queueSize > 0;
        [self->_frameQueue setHighWaterMark:MAX(1, self->_queueSize)];
        [self->_frameQueue clear];
        [self invalidateDecompressionSession];
        [self restartDisplayLinkForInterpolationEnabled:NO];
        LiRequestIdrFrame();

        Log(LOG_I, @"Frame interpolation stopped");
    });
}

- (void)appDidEnterBackground {
    _appInBackground = YES;
}

- (void)appWillEnterForeground {
    _appInBackground = NO;
}

# pragma mark DisplayLink vsync callback

- (void)setupWithVideoFormat:(int)videoFormat width:(int)videoWidth height:(int)videoHeight frameRate:(int)frameRate fullRange:(BOOL)fullRange request10BitCodec:(BOOL)request10BitCodec
{
    self->_videoFormat = videoFormat;
    self->_videoWidth = videoWidth;
    self->_videoHeight = videoHeight;
    self->_frameRate = frameRate;
    self->_fullRange = fullRange;
    self->_request10BitCodec = request10BitCodec;
    self->_proresFormatHdr = NO;
    self->_firstFrameShown = NO;
    self->_proresFormatMetadataVersion = UINT32_MAX;
    self->_lastHostFramePts = 0.0;
    atomic_store_explicit(&_avsbNeedsRecovery, false, memory_order_release);
    atomic_store_explicit(&_avsbAwaitingIdr, false, memory_order_release);
    atomic_store_explicit(&_avsbResetDecoderOnNextIdr, false, memory_order_release);
    @synchronized(_displayLayerLock) {
        _avsbLastIdrRequestTime = 0.0;
    }

    // reset plot data in case we've already used it for a previous renderer
    [[ImGuiPlots sharedInstance] clearData];

    DataManager* dataMan = [[DataManager alloc] init];
    TemporarySettings* settings = [dataMan getSettings];
    BOOL isPyrowave = (videoFormat & VIDEO_FORMAT_MASK_PYROWAVE) != 0;
    BOOL forceMetal = isPyrowave || (settings.preferredCodec == TemporarySettingsCodecPreferencePyrowave && [PyroWaveDecoder isSupported]);

    if (_pyrowaveDecoder) {
        [_pyrowaveDecoder invalidate];
        _pyrowaveDecoder = nil;
    }

    if ([settings.renderingBackend integerValue] == RENDER_AVSB && !forceMetal) {
        _renderingBackend = RENDER_AVSB;
        [self updateDisplayLayerLayout];
        [_frameQueue setLatestFrameOnly:NO];
        
        if (kEnableFrameInterpolation) {
            _frameInterpolator = [[FrameInterpolator alloc]
                initWithMaximumDimension:settings.interpolationMaximumDimension.integerValue
                maximumPixelCount:settings.interpolationMaximumPixelCount.integerValue];
            _frameInterpolator.isEnabled = YES;
        }
        
        // Choose the appropriate selector based on frame pacing mode
        SEL displayLinkSelector;
        if (_framePacingMode == FramePacingModeLegacy) {
            // Legacy frame pacing: pull from moonlight-common-c on CADisplayLink
            displayLinkSelector = @selector(displayLinkCallback:);
        } else if (_framePacingMode == FramePacingModeOff) {
            // Off mode submits directly from VideoRecv with DisplayImmediately;
            // keep CADisplayLink active only to hold 120Hz ProMotion and recover failed layers.
            displayLinkSelector = @selector(displayLinkKeepaliveCallback:);
        } else {
            // PACING_MODE_VSYNC:
            // Deliver 1 frame at each vsync interval. Ignores server pts timestamps.
            // Drop frames intelligently to maintain chosen queue size.
            // Queue-based frame pacing: use renderModeAVSB
            displayLinkSelector = @selector(renderModeAVSB:);
        }
        
        _displayLink = [CADisplayLink displayLinkWithTarget:self selector:displayLinkSelector];

        NSInteger targetFrameRate = [self displayLinkFrameRateForInterpolationEnabled:self->_frameInterpolator != nil];

        if (@available(iOS 15.0, tvOS 15.0, *)) {
            _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(targetFrameRate, targetFrameRate, targetFrameRate);
        }
        else {
            _displayLink.preferredFramesPerSecond = targetFrameRate;
        }
        [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSDefaultRunLoopMode];
    } else {
        _renderingBackend = RENDER_METAL;
        [self _removeDisplayLayerIfPresent];
        if (_framePacingMode == FramePacingModeOff) {
            [_frameQueue setLatestFrameOnly:YES];
            [_frameQueue setHighWaterMark:1];
        } else {
            [_frameQueue setLatestFrameOnly:NO];
            [_frameQueue setHighWaterMark:MAX(1, _queueSize)];
        }
        // RENDER_METAL begins in StreamFrameViewController.
    }

    if (isPyrowave) {
        id<MTLDevice> metalDevice = MTLCreateSystemDefaultDevice();
        _pyrowaveDecoder = [[PyroWaveDecoder alloc] initWithDevice:metalDevice
                                                      commandQueue:nil
                                                             width:videoWidth
                                                            height:videoHeight
                                                         chroma444:(videoFormat & VIDEO_FORMAT_MASK_YUV444) != 0
                                                           is10Bit:(videoFormat & VIDEO_FORMAT_MASK_10BIT) != 0];
        if (!_pyrowaveDecoder) {
            Log(LOG_E, @"Failed to initialize PyroWave Metal decoder (%dx%d)", videoWidth, videoHeight);
        }
        if (videoWidth > 0 && videoHeight > 0) {
            float newAspectRatio = (float)videoWidth / (float)videoHeight;
            if (fabsf(newAspectRatio - _decodedAspectRatio) > 0.001f) {
                _decodedAspectRatio = newAspectRatio;
                dispatch_async(dispatch_get_main_queue(), ^{
                    self->_streamAspectRatio = newAspectRatio;
                    if ([self->_view respondsToSelector:@selector(setStreamAspectRatio:)]) {
                        self->_view.streamAspectRatio = newAspectRatio;
                    }
                    [self updateDisplayLayerLayout];
                    [[NSNotificationCenter defaultCenter] postNotificationName:@"StreamAspectRatioChanged"
                                                                        object:self
                                                                      userInfo:@{@"aspectRatio": @(newAspectRatio)}];
                });
            }
        }
    }
}


- (OSStatus)setupDecompressionSessionWithAttributes:(NSDictionary *)destinationPixelBufferAttributes
                                formatDescription:(CMVideoFormatDescriptionRef)formatDescription {
    // This method is called from within synchronized block, so no additional sync needed here
    VTDecompressionSessionRef oldSession = [self _detachDecompressionSessionLocked];
    invalidateDecompressionSessionAsync(oldSession);

    NSDictionary *videoDecoderSpecification = nil;
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 17.0, tvOS 17.0, *)) {
        videoDecoderSpecification = @{
            (id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder : @YES
        };
    }
#endif

    OSStatus status = VTDecompressionSessionCreate(kCFAllocatorDefault,
                                                   formatDescription,
                                                   (__bridge CFDictionaryRef)videoDecoderSpecification,
                                                   (__bridge CFDictionaryRef)destinationPixelBufferAttributes,
                                                   nil,
                                                   &_decompressionSession);
    if (status != noErr) {
        Log(LOG_E, @"Failed to create VTDecompressionSession, status %d", status);
        return status;
    }

    if (_decompressionSession != NULL) {
        VTSessionSetProperty(_decompressionSession, kVTDecompressionPropertyKey_RealTime, kCFBooleanTrue);
#if !TARGET_OS_SIMULATOR
        if (@available(iOS 17.0, tvOS 17.0, *)) {
            VTSessionSetProperty(_decompressionSession, kVTDecompressionPropertyKey_GeneratePerFrameHDRDisplayMetadata, kCFBooleanTrue);
        }
#endif
    }
    return status;
}

- (void)setupDecompressionSessionForFormatDescription:(CMVideoFormatDescriptionRef)formatDescription {
#if TARGET_OS_SIMULATOR
    NSNumber *pixelFormat = @(kCVPixelFormatType_32BGRA);
    NSMutableDictionary *destinationPixelBufferAttributes = [@{
        (id)kCVPixelBufferPixelFormatTypeKey : pixelFormat,
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{
            (id)kIOSurfaceIsGlobal : @YES
        },
    } mutableCopy];
#else
    NSNumber *nativePixelFormat = nil;
    if (self->_videoFormat & VIDEO_FORMAT_MASK_PRORES) {
        if (self->_videoFormat & (VIDEO_FORMAT_PRORES_4444 | VIDEO_FORMAT_PRORES_4444_HDR)) {
            // Native 10-bit 4:4:4 legal-range biplanar output ('x444') stays on Apple Silicon ProRes HW decode (~5ms vs ~30ms SW for 'xf44').
            nativePixelFormat = @(kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange);
        } else {
            // Native 10-bit 4:2:2 biplanar output ('x422') avoids chroma conversion in VT hardware decode.
            nativePixelFormat = @(kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange);
        }
    } else if (self->_videoFormat & VIDEO_FORMAT_MASK_YUV444) {
        NSNumber *frFormat = _request10BitCodec ? @(kCVPixelFormatType_444YpCbCr10BiPlanarFullRange) : @(kCVPixelFormatType_444YpCbCr8BiPlanarFullRange);
        NSNumber *vrFormat = _request10BitCodec ? @(kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange) : @(kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange);
        nativePixelFormat = self->_fullRange ? frFormat : vrFormat;
    } else {
        NSNumber *frFormat = _request10BitCodec ? @(kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) : @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        NSNumber *vrFormat = _request10BitCodec ? @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) : @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
        nativePixelFormat = self->_fullRange ? frFormat : vrFormat;
    }
    BOOL interpolationRequested = self->_frameInterpolator != nil;
    OSType interpolationPixelFormat = 0;
    if (interpolationRequested) {
        interpolationPixelFormat = [FrameInterpolator supportedPixelFormatClosestTo:nativePixelFormat.unsignedIntValue];
        if (interpolationPixelFormat == 0) {
            LogOnce(LOG_W, @"Frame interpolation disabled because the device reports no supported pixel format");
            [self->_frameInterpolator reset];
            self->_frameInterpolator = nil;
            interpolationRequested = NO;
            [self restartDisplayLinkForInterpolationEnabled:NO];
        }
    }
    NSNumber *pixelFormat = interpolationRequested ? @(interpolationPixelFormat) : nativePixelFormat;
    if (interpolationRequested) {
        LogOnce(LOG_I, @"Frame interpolation enabled; requesting pixel format %@ from VTDecompressionSession", pixelFormat);
    }
    NSMutableDictionary *destinationPixelBufferAttributes = [@{
        (id)kCVPixelBufferPixelFormatTypeKey : pixelFormat
    } mutableCopy];
    if (interpolationRequested) {
        destinationPixelBufferAttributes[(id)kCVPixelBufferIOSurfacePropertiesKey] = @{};
    }
#endif

#if !TARGET_OS_SIMULATOR
    if (!interpolationRequested) {
        [self setupDecompressionSessionWithAttributes:destinationPixelBufferAttributes formatDescription:formatDescription];
        return;
    }

    OSStatus status = [self setupDecompressionSessionWithAttributes:destinationPixelBufferAttributes formatDescription:formatDescription];
    if (status != noErr) {
        Log(LOG_W, @"Falling back from frame-interpolation decode output %@ to native pixel format %@", pixelFormat, nativePixelFormat);
        [self->_frameInterpolator reset];
        self->_frameInterpolator = nil;
        destinationPixelBufferAttributes = [@{
            (id)kCVPixelBufferPixelFormatTypeKey : nativePixelFormat
        } mutableCopy];
        [self setupDecompressionSessionWithAttributes:destinationPixelBufferAttributes formatDescription:formatDescription];

        [self restartDisplayLinkForInterpolationEnabled:NO];
    }
#else
    [self setupDecompressionSessionWithAttributes:destinationPixelBufferAttributes formatDescription:formatDescription];
#endif
    return;
}

- (void)_recoverAVSBDisplayLayerAndRequestIdr:(BOOL)force {
    if (_renderingBackend != RENDER_AVSB || appDidEnterBackgroundWithoutPip || _appInBackground) {
        return;
    }

    BOOL isProRes = (_videoFormat & VIDEO_FORMAT_MASK_PRORES) != 0;
    BOOL directSubmitMode = (_framePacingMode == FramePacingModeLegacy || _framePacingMode == FramePacingModeOff);
    BOOL shouldRequestIdr = NO;
    BOOL didFlush = NO;
    BOOL isRetry = NO;
    CFTimeInterval retryElapsed = 0.0;

    @synchronized(_displayLayerLock) {
        BOOL needsFlush = [self _displayLayerNeedsFlushLocked];
        BOOL flaggedRecovery = atomic_exchange_explicit(&_avsbNeedsRecovery, false, memory_order_acq_rel);
        CFTimeInterval now = CACurrentMediaTime();

        BOOL suppressDuplicateForce = force &&
                                      !needsFlush &&
                                      !flaggedRecovery &&
                                      directSubmitMode &&
                                      !isProRes &&
                                      atomic_load_explicit(&_avsbAwaitingIdr, memory_order_acquire) &&
                                      (now - _avsbLastIdrRequestTime) < 0.2;

        if (!suppressDuplicateForce && (force || needsFlush || flaggedRecovery)) {
            [self _flushDisplayLayerLocked:NO];
            didFlush = YES;
            if (directSubmitMode && !isProRes) {
                atomic_store_explicit(&_avsbAwaitingIdr, true, memory_order_release);
                atomic_store_explicit(&_avsbResetDecoderOnNextIdr, true, memory_order_release);
            }
            _avsbLastIdrRequestTime = now;
            shouldRequestIdr = YES;
        } else if (directSubmitMode &&
                   !isProRes &&
                   atomic_load_explicit(&_avsbAwaitingIdr, memory_order_acquire) &&
                   (now - _avsbLastIdrRequestTime) >= 0.5) {
            retryElapsed = now - _avsbLastIdrRequestTime;
            _avsbLastIdrRequestTime = now;
            shouldRequestIdr = YES;
            isRetry = YES;
        }
    }

    if (!shouldRequestIdr) {
        return;
    }

    if (isRetry) {
        Log(LOG_W, @"Still awaiting AVSB recovery IDR after %.2fs; requesting another IDR", retryElapsed);
    } else if (didFlush) {
        Log(LOG_I, @"Recovered AVSB display layer (force=%d); requesting IDR frame", force ? 1 : 0);
    }

    if (!directSubmitMode) {
        [_frameQueue clear];
        [self invalidateDecompressionSession];
        if (!isProRes) {
            atomic_store_explicit(&_decompressionSessionNeedsReset, true, memory_order_release);
        }
    }

    [self updateDisplayLayerLayout];
    if (_firstFrameShown) {
        dispatch_block_t ensureVisible = ^{
            if (self->_displayLayer.hidden) {
                self->_displayLayer.hidden = NO;
            }
        };
        if ([NSThread isMainThread]) {
            ensureVisible();
        } else {
            dispatch_async(dispatch_get_main_queue(), ensureVisible);
        }
    }

    LiRequestIdrFrame();
}

- (void) checkDisplayLayer {
    [self _recoverAVSBDisplayLayerAndRequestIdr:NO];
}

int DrSubmitDecodeUnit(PDECODE_UNIT decodeUnit);

#pragma mark DisplayLink - Frame Pacing - Vsync with FrameQueue

/*
// This frame pacing method was inspired by the behavior of moonlight-qt's Pacer class, although it has evolved
// a few additional features. Incoming frames from Sunshine are asynchronously processed into a queue by the VideoRecv thread.
// DisplayLink calls us every vsync we we try to present the most recent frame. We try to maintain a user-configurable buffer
// of 1-5 frames. If the buffer is full, every other frame is dropped which just appears to the user as a lower framerate stream. */
- (void)renderModeAVSB:(CADisplayLink *)link {
    // NSTimeInterval current = link.targetTimestamp;
    // NSLog(@"link %f", link.duration);
    // previousLinkTime = current;
    
    CFTimeInterval start = link.timestamp;
    CFTimeInterval targetTime = link.targetTimestamp;
    static CFTimeInterval lastTargetLocal = 0.0f;
    CFTimeInterval dl0 = CACurrentMediaTime();
     
    /*
    static int lateCallbacks = 0;
    if (dl0 > nextFrameTime) {
        // we already missed it, count how often this happens
        lateCallbacks++;
        return;
    }*/
    
    [self checkDisplayLayer];
    
    CFTimeInterval waitFor = targetTime - dl0;
    
    /*
    if (waitFor < 0.001f) {
        NSLog(@"waitFor %f", waitFor);
        // waitFor = isIPhone ? waitFor : 0.0f;
        waitFor = 0.0f;
    }
    */
        
    if(_needRequeuing ? _frameQueue.count>MAX(_queueSize-1,0) : true){
    // if(true){
        _needRequeuing = false;
        if(_asyncFrameDequeue){
            [_frameQueue dequeueWithTimeout:waitFor completion:^(Frame *frame) {
                if (frame) {
                    // LogOnce(LOG_I, @"Frame pacing: using AVSampleBufferDisplayLayer target %f Hz with %d FPS stream", 1.0f / (deadline - start), self->_frameRate);
                    [self renderFrame:frame atTime:CMTimeMakeWithSeconds(targetTime, NSEC_PER_SEC)];
                }
            }];
        }
        else{
            Frame *frame = [_frameQueue dequeueWithTimeoutSync:waitFor];
            if (frame) {
                // CFTimeInterval dl1 = CACurrentMediaTime();
                
                // LogOnce(LOG_I, @"Frame pacing: using AVSampleBufferDisplayLayer target %f Hz with %d FPS stream", 1.0f / (deadline - start), self->_frameRate);
                
                // The system works best with properly timed video frames, which we time to the end of the next vsync period,
                // the earliest they can be displayed due to double-buffering.
                CFTimeInterval targetLocal = targetTime;
                
                [self renderFrame:frame atTime:CMTimeMakeWithSeconds(targetLocal, NSEC_PER_SEC)];
                
#ifdef DISPLAYLINK_VERBOSE
                Log(LOG_I, @"[%.3f] rendering frame %d, waitFor %.3f ms, overhead %.3f ms, lateCallbacks %d, queue size %d",
                    deadline, frame.frameNumber, waitFor * 1000.0, avgOverhead * 1000.0, lateCallbacks, [_frameQueue count]);
#endif
                
                // Update metrics
                if (lastTargetLocal != 0) {
                    CFTimeInterval frametime = targetLocal - lastTargetLocal;
                    if (frametime > targetTime - start + 0.0005f) {
                        // we missed a callback
                        // Log(LOG_W, @"*** slow frametime %.3f ms", frametime * 1000.0);
                    }
                    if (!self->_appInBackground) {
                        [[ImGuiPlots sharedInstance] observeFloat:PLOT_FRAMETIME value:frametime * 1000.0];
                    }
                }
                lastTargetLocal = targetLocal;
            }
        }
    }
}

#pragma mark DisplayLink - Off Mode Keepalive & Legacy Frame Pacing

- (void)displayLinkKeepaliveCallback:(CADisplayLink *)sender
{
    [self checkDisplayLayer];
}

// Legacy frame pacing callback - matches upstream/Integration behavior exactly
- (void)displayLinkCallback:(CADisplayLink *)sender
{
    VIDEO_FRAME_HANDLE handle;
    PDECODE_UNIT du;

    if (appDidEnterBackgroundWithoutPip) {
        return;
    }
    [self checkDisplayLayer];

    while (LiPollNextVideoFrame(&handle, &du)) {
        LiCompleteVideoFrame(handle, DrSubmitDecodeUnit(du));
        
        // Skip frame pacing logic if frame pacing is off
        if (_framePacingMode != FramePacingModeOff) {
            // Calculate the actual display refresh rate
            double displayRefreshRate = 1 / (_displayLink.targetTimestamp - _displayLink.timestamp);
            
            // Only pace frames if the display refresh rate is >= 90% of our stream frame rate.
            // Battery saver, accessibility settings, or device thermals can cause the actual
            // refresh rate of the display to drop below the physical maximum.
            if (displayRefreshRate >= _frameRate * 0.9f) {
                // Keep one pending frame to smooth out gaps due to
                // network jitter at the cost of 1 frame of latency
                if (LiGetPendingVideoFrames() == 1) {
                    break;
                }
            }
        }
    }
}

// Render frame at a specific targetTime
- (void)renderFrame:(Frame *)frame atTime:(CMTime)targetTime {
    // if (kEnableFrameInterpolation && self->_frameInterpolator != nil) {
        // [self logColorMetadataForFrameIfNeeded:frame];
    // }
    
    CMSampleBufferSetOutputPresentationTimeStamp(frame.sampleBuffer, targetTime);

    if (_enableTimebase && self->_displayLayer != nil && [self->_displayLayer controlTimebase] == NULL) {
        // On first frame, set timebase to the initial presentation time.
        // This will let us present frames using the local clock (vsync pacing) or
        // the pts timestamps from the host.
        CMTimebaseRef timebase = NULL;
        CMTimebaseCreateWithSourceClock(CFAllocatorGetDefault(), CMClockGetHostTimeClock(), &timebase);

        // Set the timebase to the initial pts here
        CMTime pts = CMSampleBufferGetOutputPresentationTimeStamp(frame.sampleBuffer);
        CMTimebaseSetTime(timebase, pts);
        CMTimebaseSetRate(timebase, 1.0);

        [self->_displayLayer setControlTimebase:timebase];
        if (timebase) {
            CFRelease(timebase);
        }
        Log(LOG_I, @"Setting timebase for stream to %d / %d", pts.value, pts.timescale);
    }

    @synchronized(self->_displayLayerLock) {
        if (appDidEnterBackgroundWithoutPip) {
            atomic_store_explicit(&self->_avsbNeedsRecovery, true, memory_order_release);
        } else {
            if ([self _displayLayerNeedsFlushLocked]) {
                [self _flushDisplayLayerLocked:NO];
            }
            [self _enqueueSampleBufferLocked:frame.sampleBuffer];
            if (kEnableFrameInterpolation && frame.isInterpolated) {
                atomic_fetch_add_explicit(&_renderedInterpolatedFrameCount, 1, memory_order_relaxed);
            }
        }
    }

#ifdef DISPLAYLINK_VERBOSE
    // Some OS-level metrics I'm not sure what to do with
    if (@available(iOS 17.4, tvOS 17.4, *)) {
        if (frame.frameNumber % 600 == 0) {
            [self->_displayLayer.sampleBufferRenderer loadVideoPerformanceMetricsWithCompletionHandler:^(AVVideoPerformanceMetrics * videoMetrics) {
                Log(LOG_I, @"AVVideoPerformanceMetrics: frames %d, dropped %d (%.1f%%), optimized %d (%.1f%%), accumulatedDelay %f",
                    videoMetrics.totalNumberOfFrames, // The total number of frames that display if no frames drop.
                    videoMetrics.numberOfDroppedFrames, // The total number of frames the system drops prior to decoding or from missing the display deadline
                    ((double)videoMetrics.numberOfDroppedFrames / videoMetrics.totalNumberOfFrames) * 100.0,
                    videoMetrics.numberOfFramesDisplayedUsingOptimizedCompositing, // The total number of full screen frames rendered in a special power-efficient mode that didn’t require compositing with other UI elements.
                    ((double)videoMetrics.numberOfFramesDisplayedUsingOptimizedCompositing / videoMetrics.totalNumberOfFrames) * 100.0,
                    videoMetrics.totalAccumulatedFrameDelay); // The accumulated amount of time between the prescribed presentation times of displayed video frames and their actual time of display.
            }];
        }
    }
#endif

    if (frame.frameType == FRAME_TYPE_IDR) {
        // Ensure the layer is visible now
        self->_displayLayer.hidden = NO;

        // Tell our parent VC to hide the progress indicator
        [self->_callbacks videoContentShown];
    }
}

/*
- (void)logColorMetadataForFrameIfNeeded:(Frame *)frame {
    BOOL *logged = frame.isInterpolated ?
        &_loggedInterpolatedFrameColorMetadata :
        &_loggedSourceFrameColorMetadata;
    if (*logged || frame.sampleBuffer == nil) {
        return;
    }
    *logged = YES;

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(frame.sampleBuffer);
    CMFormatDescriptionRef formatDescription = CMSampleBufferGetFormatDescription(frame.sampleBuffer);
    if (imageBuffer == nil) {
        Log(LOG_W, @"[FrameColor] %@ frame has no image buffer",
            frame.isInterpolated ? @"interpolated" : @"source");
        return;
    }

    OSType pixelFormat = CVPixelBufferGetPixelFormatType(imageBuffer);
    char fourCC[5] = {
        (char)((pixelFormat >> 24) & 0xff),
        (char)((pixelFormat >> 16) & 0xff),
        (char)((pixelFormat >> 8) & 0xff),
        (char)(pixelFormat & 0xff),
        '\0'
    };

    CFTypeRef bufferTransfer = CVBufferGetAttachment(
        imageBuffer, kCVImageBufferTransferFunctionKey, NULL);
    CFTypeRef bufferPrimaries = CVBufferGetAttachment(
        imageBuffer, kCVImageBufferColorPrimariesKey, NULL);
    CFTypeRef bufferMatrix = CVBufferGetAttachment(
        imageBuffer, kCVImageBufferYCbCrMatrixKey, NULL);
    CFTypeRef bufferMastering = CVBufferGetAttachment(
        imageBuffer, kCVImageBufferMasteringDisplayColorVolumeKey, NULL);
    CFTypeRef bufferContentLight = CVBufferGetAttachment(
        imageBuffer, kCVImageBufferContentLightLevelInfoKey, NULL);

    CFDictionaryRef extensions = formatDescription != nil ?
        CMFormatDescriptionGetExtensions(formatDescription) : NULL;
    CFTypeRef formatTransfer = extensions != NULL ?
        CFDictionaryGetValue(extensions, kCMFormatDescriptionExtension_TransferFunction) : NULL;
    CFTypeRef formatPrimaries = extensions != NULL ?
        CFDictionaryGetValue(extensions, kCMFormatDescriptionExtension_ColorPrimaries) : NULL;
    CFTypeRef formatMatrix = extensions != NULL ?
        CFDictionaryGetValue(extensions, kCMFormatDescriptionExtension_YCbCrMatrix) : NULL;
    CFTypeRef formatMastering = extensions != NULL ?
        CFDictionaryGetValue(extensions, kCMFormatDescriptionExtension_MasteringDisplayColorVolume) : NULL;
    CFTypeRef formatContentLight = extensions != NULL ?
        CFDictionaryGetValue(extensions, kCMFormatDescriptionExtension_ContentLightLevelInfo) : NULL;

    Log(LOG_I,
        @"[FrameColor] %@ frame: %dx%d pixelFormat=%s (%u); "
         "buffer transfer=%@ primaries=%@ matrix=%@ mastering=%@ contentLight=%@; "
         "format transfer=%@ primaries=%@ matrix=%@ mastering=%@ contentLight=%@",
        frame.isInterpolated ? @"interpolated" : @"source",
        (int)CVPixelBufferGetWidth(imageBuffer),
        (int)CVPixelBufferGetHeight(imageBuffer),
        fourCC,
        (unsigned int)pixelFormat,
        (__bridge id)bufferTransfer,
        (__bridge id)bufferPrimaries,
        (__bridge id)bufferMatrix,
        bufferMastering != NULL ? @"present" : @"nil",
        bufferContentLight != NULL ? @"present" : @"nil",
        (__bridge id)formatTransfer,
        (__bridge id)formatPrimaries,
        (__bridge id)formatMatrix,
        formatMastering != NULL ? @"present" : @"nil",
        formatContentLight != NULL ? @"present" : @"nil");
} */
 
- (void)stop{
    [[NSNotificationCenter defaultCenter] removeObserver:self];
    [_displayLink invalidate];
}

- (void)dealloc {
    [[NSNotificationCenter defaultCenter] removeObserver:self];
    [_pyrowaveDecoder invalidate];
    _pyrowaveDecoder = nil;
    if (_decompressionSession != NULL) {
        VTDecompressionSessionInvalidate(_decompressionSession);
        CFRelease(_decompressionSession);
        _decompressionSession = NULL;
    }
    if (_formatDesc != NULL) {
        CFRelease(_formatDesc);
    }
    if (_formatDescImageBuffer != NULL) {
        CFRelease(_formatDescImageBuffer);
    }
}

- (void)cleanup{
    @synchronized([VideoDecoderRenderer class]) {
        if (sActiveRenderer == self) {
            sActiveRenderer = nil;
        }
    }

    dispatch_async(dispatch_get_main_queue(), ^{
        [[NSNotificationCenter defaultCenter] removeObserver:self];
        [self->_frameQueue stopForOwner:self];
        [self->_pyrowaveDecoder invalidate];
        self->_pyrowaveDecoder = nil;
        
        if (self->_renderingBackend == RENDER_AVSB) {
            [self->_displayLink invalidate];
        }
        [self invalidateDecompressionSession];
        if (self->_frameInterpolator != nil) {
            [self->_frameInterpolator reset];
        }
    });
}

#define NAL_LENGTH_PREFIX_SIZE 4

- (OSStatus)appendNaluToFrameBuffer:(CMBlockBufferRef)frameBuffer
                          dataBlock:(CMBlockBufferRef)dataBuffer
                      payloadOffset:(int)payloadOffset
                      payloadLength:(int)payloadLength
{
    OSStatus status;
    size_t oldOffset = CMBlockBufferGetDataLength(frameBuffer);

    // Append a 4 byte buffer to the frame block for the length prefix
    status = CMBlockBufferAppendMemoryBlock(frameBuffer, NULL,
                                            NAL_LENGTH_PREFIX_SIZE,
                                            kCFAllocatorDefault, NULL, 0,
                                            NAL_LENGTH_PREFIX_SIZE, 0);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferAppendMemoryBlock failed: %d", (int)status);
        return status;
    }

    // Write the big-endian length prefix to the new buffer
    const uint32_t dataLength = (uint32_t)payloadLength;
    const uint8_t lengthBytes[] = {(uint8_t)(dataLength >> 24), (uint8_t)(dataLength >> 16),
                                   (uint8_t)(dataLength >> 8), (uint8_t)dataLength};
    status = CMBlockBufferReplaceDataBytes(lengthBytes, frameBuffer,
                                           oldOffset, NAL_LENGTH_PREFIX_SIZE);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferReplaceDataBytes failed: %d", (int)status);
        return status;
    }

    // Attach the data buffer slice to the frame buffer by reference
    status = CMBlockBufferAppendBufferReference(frameBuffer, dataBuffer, (size_t)payloadOffset, (size_t)payloadLength, 0);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferAppendBufferReference failed: %d", (int)status);
        return status;
    }

    return noErr;
}

- (NSData*)getAv1CodecConfigurationBox:(NSData*)frameData  {
    AVIOContext* ioctx = NULL;
    int err;

    err = avio_open_dyn_buf(&ioctx);
    if (err < 0) {
        Log(LOG_E, @"avio_open_dyn_buf() failed: %d", err);
        return nil;
    }

    // Submit the IDR frame to write the av1C blob
    err = ff_isom_write_av1c(ioctx, (uint8_t*)frameData.bytes, (int)frameData.length, 1);
    if (err < 0) {
        Log(LOG_E, @"ff_isom_write_av1c() failed: %d", err);
        // Fall-through to close and free buffer
    }

    // Close the dynbuf and get the underlying buffer back (which we must free)
    uint8_t* av1cBuf = NULL;
    int av1cBufLen = avio_close_dyn_buf(ioctx, &av1cBuf);

    Log(LOG_I, @"av1C block is %d bytes", av1cBufLen);

    // Only return data if ff_isom_write_av1c() was successful
    NSData* data = nil;
    if (err >= 0 && av1cBufLen > 0) {
        data = [NSData dataWithBytes:av1cBuf length:av1cBufLen];
    }
    else {
        data = nil;
    }

    av_free(av1cBuf);
    return data;
}

// Much of this logic comes from Chrome
- (CMVideoFormatDescriptionRef)createAV1FormatDescriptionForIDRFrame:(NSData*)frameData {
    NSMutableDictionary* extensions = [[NSMutableDictionary alloc] init];

    CodedBitstreamContext* cbsCtx = NULL;
    int err = ff_cbs_init(&cbsCtx, AV_CODEC_ID_AV1, NULL);
    if (err < 0) {
        Log(LOG_E, @"ff_cbs_init() failed: %d", err);
        return nil;
    }

    AVPacket avPacket = {};
    avPacket.data = (uint8_t*)frameData.bytes;
    avPacket.size = (int)frameData.length;

    // Read the sequence header OBU
    CodedBitstreamFragment cbsFrag = {};
    err = ff_cbs_read_packet(cbsCtx, &cbsFrag, &avPacket);
    if (err < 0) {
        Log(LOG_E, @"ff_cbs_read_packet() failed: %d", err);
        ff_cbs_close(&cbsCtx);
        return nil;
    }

#define SET_CFSTR_EXTENSION(key, value) extensions[(__bridge NSString*)key] = (__bridge NSString*)(value)
#define SET_EXTENSION(key, value) extensions[(__bridge NSString*)key] = (value)

    SET_EXTENSION(kCMFormatDescriptionExtension_FormatName, @"av01");

    // We use the value for YUV without alpha, same as Chrome
    // https://developer.apple.com/library/archive/qa/qa1183/_index.html
    SET_EXTENSION(kCMFormatDescriptionExtension_Depth, @24);

    CodedBitstreamAV1Context* bitstreamCtx = (CodedBitstreamAV1Context*)cbsCtx->priv_data;
    AV1RawSequenceHeader* seqHeader = bitstreamCtx->sequence_header;
    if (seqHeader == NULL) {
        Log(LOG_E, @"AV1 sequence header not found in IDR frame!");
        ff_cbs_fragment_free(&cbsFrag);
        ff_cbs_close(&cbsCtx);
        return nil;
    }

    switch (seqHeader->color_config.color_primaries) {
        case 1: // CP_BT_709
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ColorPrimaries,
                                kCMFormatDescriptionColorPrimaries_ITU_R_709_2);
            break;

        case 6: // CP_BT_601
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ColorPrimaries,
                                kCMFormatDescriptionColorPrimaries_SMPTE_C);
            break;

        case 9: // CP_BT_2020
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ColorPrimaries,
                                kCMFormatDescriptionColorPrimaries_ITU_R_2020);
            break;

        default:
            Log(LOG_W, @"Unsupported color_primaries value: %d", seqHeader->color_config.color_primaries);
            break;
    }

    switch (seqHeader->color_config.transfer_characteristics) {
        case 1: // TC_BT_709
        case 6: // TC_BT_601
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_ITU_R_709_2);
            break;

        case 7: // TC_SMPTE_240
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_SMPTE_240M_1995);
            break;

        case 8: // TC_LINEAR
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_Linear);
            break;

        case 14: // TC_BT_2020_10_BIT
        case 15: // TC_BT_2020_12_BIT
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_ITU_R_2020);
            break;

        case 16: // TC_SMPTE_2084
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ);
            break;

        case 17: // TC_HLG
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG);
            break;

        default:
            Log(LOG_W, @"Unsupported transfer_characteristics value: %d", seqHeader->color_config.transfer_characteristics);
            break;
    }

    switch (seqHeader->color_config.matrix_coefficients) {
        case 1: // MC_BT_709
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2);
            break;

        case 6: // MC_BT_601
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_ITU_R_601_4);
            break;

        case 7: // MC_SMPTE_240
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_SMPTE_240M_1995);
            break;

        case 9: // MC_BT_2020_NCL
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_ITU_R_2020);
            break;

        default:
            Log(LOG_W, @"Unsupported matrix_coefficients value: %d", seqHeader->color_config.matrix_coefficients);
            break;
    }

    Log(LOG_I, @"AV1 video range: %@", seqHeader->color_config.color_range == 1 ? @"full" : @"limited");
    SET_EXTENSION(kCMFormatDescriptionExtension_FullRangeVideo, @(seqHeader->color_config.color_range == 1));

    // Progressive content
    SET_EXTENSION(kCMFormatDescriptionExtension_FieldCount, @(1));

    switch (seqHeader->color_config.chroma_sample_position) {
        case 1: // CSP_VERTICAL
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ChromaLocationTopField,
                                kCMFormatDescriptionChromaLocation_Left);
            break;

        case 2: // CSP_COLOCATED
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ChromaLocationTopField,
                                kCMFormatDescriptionChromaLocation_TopLeft);
            break;

        default:
            Log(LOG_W, @"Unsupported chroma_sample_position value: %d", seqHeader->color_config.chroma_sample_position);
            break;
    }

    if (_contentLightLevelInfo) {
        SET_EXTENSION(kCMFormatDescriptionExtension_ContentLightLevelInfo, _contentLightLevelInfo);
    }

    if (_masteringDisplayColorVolume) {
        SET_EXTENSION(kCMFormatDescriptionExtension_MasteringDisplayColorVolume, _masteringDisplayColorVolume);
    }

    // Referenced the VP9 code in Chrome that performs a similar function
    // https://source.chromium.org/chromium/chromium/src/+/main:media/gpu/mac/vt_config_util.mm;drc=977dc02c431b4979e34c7792bc3d646f649dacb4;l=155
    extensions[(__bridge NSString*)kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms] =
        @{
            @"av1C" : [self getAv1CodecConfigurationBox:frameData],
        };
    extensions[@"BitsPerComponent"] = @(bitstreamCtx->bit_depth);

#undef SET_EXTENSION
#undef SET_CFSTR_EXTENSION

    // AV1 doesn't have a special format description function like H.264 and HEVC have, so we just use the generic one
    CMVideoFormatDescriptionRef formatDesc = NULL;
    OSStatus status = CMVideoFormatDescriptionCreate(kCFAllocatorDefault, kCMVideoCodecType_AV1,
                                                     bitstreamCtx->frame_width, bitstreamCtx->frame_height,
                                                     (__bridge CFDictionaryRef)extensions,
                                                     &formatDesc);
    if (status != noErr) {
        Log(LOG_E, @"Failed to create AV1 format description: %d", (int)status);
        formatDesc = NULL;
    }

    LogOnce(LOG_I, @"AV1 extensions: %@", extensions);
    LogOnce(LOG_I, @"AV1 format description: %@", formatDesc);

    ff_cbs_fragment_free(&cbsFrag);
    ff_cbs_close(&cbsCtx);
    return formatDesc;
}

- (CMVideoFormatDescriptionRef)createProResFormatDescriptionWithHdr:(BOOL)hdrActive {
    CMVideoCodecType codecType = kCMVideoCodecType_AppleProRes422LT;
    if (_videoFormat & (VIDEO_FORMAT_PRORES_422_PROXY | VIDEO_FORMAT_PRORES_422_PROXY_HDR)) {
        codecType = kCMVideoCodecType_AppleProRes422Proxy;
    } else if (_videoFormat & (VIDEO_FORMAT_PRORES_422 | VIDEO_FORMAT_PRORES_422_HDR)) {
        codecType = kCMVideoCodecType_AppleProRes422;
    } else if (_videoFormat & (VIDEO_FORMAT_PRORES_4444 | VIDEO_FORMAT_PRORES_4444_HDR)) {
        codecType = kCMVideoCodecType_AppleProRes4444;
    }

    NSMutableDictionary *extensions = [NSMutableDictionary dictionary];
    extensions[(__bridge NSString *)kCMFormatDescriptionExtension_FullRangeVideo] = @NO;
    if (hdrActive) {
        extensions[(__bridge NSString *)kCMFormatDescriptionExtension_ColorPrimaries] =
            (__bridge NSString *)kCMFormatDescriptionColorPrimaries_ITU_R_2020;
        extensions[(__bridge NSString *)kCMFormatDescriptionExtension_TransferFunction] =
            (__bridge NSString *)kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ;
        extensions[(__bridge NSString *)kCMFormatDescriptionExtension_YCbCrMatrix] =
            (__bridge NSString *)kCMFormatDescriptionYCbCrMatrix_ITU_R_2020;
        if (_masteringDisplayColorVolume) {
            extensions[(__bridge NSString *)kCMFormatDescriptionExtension_MasteringDisplayColorVolume] = _masteringDisplayColorVolume;
        }
        if (_contentLightLevelInfo) {
            extensions[(__bridge NSString *)kCMFormatDescriptionExtension_ContentLightLevelInfo] = _contentLightLevelInfo;
        }
    } else {
        extensions[(__bridge NSString *)kCMFormatDescriptionExtension_ColorPrimaries] =
            (__bridge NSString *)kCMFormatDescriptionColorPrimaries_ITU_R_709_2;
        extensions[(__bridge NSString *)kCMFormatDescriptionExtension_TransferFunction] =
            (__bridge NSString *)kCMFormatDescriptionTransferFunction_ITU_R_709_2;
        extensions[(__bridge NSString *)kCMFormatDescriptionExtension_YCbCrMatrix] =
            (__bridge NSString *)kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2;
    }

    CMVideoFormatDescriptionRef formatDesc = NULL;
    OSStatus status = CMVideoFormatDescriptionCreate(kCFAllocatorDefault,
                                                     codecType,
                                                     _videoWidth,
                                                     _videoHeight,
                                                     (__bridge CFDictionaryRef)extensions,
                                                     &formatDesc);
    if (status != noErr) {
        Log(LOG_E, @"Failed to create Apple ProRes format description: %d", (int)status);
        return NULL;
    }
    Log(LOG_I, @"Constructed Apple ProRes format description (%dx%d, hdr=%d)", _videoWidth, _videoHeight, hdrActive);
    return formatDesc;
}

#pragma mark VideoRecv thread - Decoder

- (void)_notifyFirstFrameShownIfNeeded {
    BOOL shouldNotify = NO;
    os_unfair_lock_lock(&_metricsLock);
    if (!_firstFrameShown) {
        _firstFrameShown = YES;
        shouldNotify = YES;
    }
    os_unfair_lock_unlock(&_metricsLock);
    if (!shouldNotify) {
        return;
    }

    dispatch_block_t showBlock = ^{
        [self->_callbacks videoContentShown];
    };
    if ([NSThread isMainThread]) {
        showBlock();
    } else {
        dispatch_async(dispatch_get_main_queue(), showBlock);
    }
}

- (void)_enqueueDecodedFrame:(Frame *)frame recordDecodeTime:(BOOL)recordDecodeTime decodeStartTime:(CFTimeInterval)decodeStartTime {
    if (frame == nil) {
        return;
    }

    [self _notifyFirstFrameShownIfNeeded];

    int framesDropped = [self->_frameQueue enqueue:frame withSlackSize:3];

    if (!self->_appInBackground) {
        PlotMetrics frameQueueMetrics = {};
        [[ImGuiPlots sharedInstance] observeFloatReturnMetrics:PLOT_QUEUED_FRAMES value:[self->_frameQueue count] plotMetrics:&frameQueueMetrics];
        [self safeCopyMetricsTo:&self->_frameQueueMetrics from:&frameQueueMetrics];

        [[ImGuiPlots sharedInstance] observeFloat:PLOT_DROPPED value:framesDropped];

        CFTimeInterval framePts = frame.pts;
        CFTimeInterval prevHostPts = 0.0;
        os_unfair_lock_lock(&_metricsLock);
        prevHostPts = self->_lastHostFramePts;
        if (framePts > prevHostPts) {
            self->_lastHostFramePts = framePts;
        }
        os_unfair_lock_unlock(&_metricsLock);
        if (prevHostPts > 0.0 && framePts > prevHostPts) {
            [[ImGuiPlots sharedInstance] observeFloat:PLOT_HOST_FRAMETIME value:(framePts - prevHostPts) * 1000.0];
        }

        if (recordDecodeTime) {
            PlotMetrics decodeMetrics = {};
            [[ImGuiPlots sharedInstance] observeFloatReturnMetrics:PLOT_DECODE value:(CACurrentMediaTime() - decodeStartTime) * 1000.0 plotMetrics:&decodeMetrics];
            [self safeCopyMetricsTo:&self->_decodeMetrics from:&decodeMetrics];
        }
    }
}

- (void)enqueueDecodedPyroWavePlanes:(NSArray<id<MTLTexture>> *)planes
                          decodeUnit:(PDECODE_UNIT)du
                          readyEvent:(id<MTLSharedEvent>)readyEvent
                          readyValue:(uint64_t)readyValue
                        releaseBlock:(void (^)(void))releaseBlock
{
    if (!planes) {
        return;
    }

    BOOL is10Bit = (_videoFormat & VIDEO_FORMAT_MASK_10BIT) != 0;
    BOOL is444 = (_videoFormat & VIDEO_FORMAT_MASK_YUV444) != 0;
    BOOL isHdr = du->hdrActive;
    int colorSpace = isHdr ? COLORSPACE_REC_2020 : COLORSPACE_REC_709;
    // shortcut: macOS ScreenCaptureKit 4:4:4 ('xf44') is always full range; add wire range negotiation if pairing with limited-range non-Apple 4:4:4 hosts
    BOOL fullRange = is444 ? YES : (is10Bit ? NO : _fullRange);

    // Enqueue PyroWave frames as FRAME_TYPE_PFRAME so FrameQueue drops stale
    // frames instead of exhausting the decoder texture pool.
    Frame *frame = [[Frame alloc] initWithMetalPlanes:planes
                                                width:(size_t)_videoWidth
                                               height:(size_t)_videoHeight
                                           colorSpace:colorSpace
                                            fullRange:fullRange
                                                isHdr:isHdr
                                              is10Bit:is10Bit
                                          frameNumber:du->frameNumber
                                            frameType:FRAME_TYPE_PFRAME
                                                  pts:CMTimeMake((int64_t)du->rtpTimestamp, 90000)
                                         releaseBlock:releaseBlock];
    frame.metalReadyEvent = readyEvent;
    frame.metalReadyValue = readyValue;

    [self _enqueueDecodedFrame:frame recordDecodeTime:NO decodeStartTime:0];
}

- (void (^)(BOOL ok))pyroWaveCompletionHandlerWithStartTime:(CFTimeInterval)decodeStartTime
{
    __weak VideoDecoderRenderer *weakSelf = self;
    return ^(BOOL ok) {
        VideoDecoderRenderer *strongSelf = weakSelf;
        if (!ok || !strongSelf || strongSelf->_appInBackground) {
            return;
        }
        PlotMetrics decodeMetrics = {};
        [[ImGuiPlots sharedInstance] observeFloatReturnMetrics:PLOT_DECODE value:(CACurrentMediaTime() - decodeStartTime) * 1000.0 plotMetrics:&decodeMetrics];
        [strongSelf safeCopyMetricsTo:&strongSelf->_decodeMetrics from:&decodeMetrics];
    };
}

- (int)submitPyroWaveBuffer:(const unsigned char *)data
                      length:(int)length
                  decodeUnit:(PDECODE_UNIT)du
             decodeStartTime:(CFTimeInterval)decodeStartTime
{
    id<MTLSharedEvent> readyEvent = nil;
    uint64_t readyValue = 0;
    void (^releaseBlock)(void) = nil;
    NSArray<id<MTLTexture>> *planes = nil;
    if (_pyrowaveDecoder && length > 0) {
        planes = [_pyrowaveDecoder decodeFrameData:data
                                             length:(size_t)length
                                         readyEvent:&readyEvent
                                         readyValue:&readyValue
                                  completionHandler:[self pyroWaveCompletionHandlerWithStartTime:decodeStartTime]
                                       releaseBlock:&releaseBlock];
    }

    [self enqueueDecodedPyroWavePlanes:planes
                            decodeUnit:du
                            readyEvent:readyEvent
                            readyValue:readyValue
                          releaseBlock:releaseBlock];
    return DR_OK;
}

- (int)submitPartialPyroWaveDecodeUnit:(PDECODE_UNIT)du
                       decodeStartTime:(CFTimeInterval)decodeStartTime
{
    if ((_videoFormat & VIDEO_FORMAT_MASK_PYROWAVE) == 0 || !_pyrowaveDecoder || !du || !du->bufferList) {
        return DR_OK;
    }

    size_t shardCount = 0;
    for (PLENTRY entry = du->bufferList; entry != NULL; entry = entry->next) {
        shardCount++;
    }
    if (shardCount == 0) {
        return DR_OK;
    }

    pyrowave_record_shard stackShards[2048];
    pyrowave_record_shard *shards = stackShards;
    if (shardCount > (sizeof(stackShards) / sizeof(stackShards[0]))) {
        shards = (pyrowave_record_shard *)malloc(shardCount * sizeof(pyrowave_record_shard));
        if (!shards) {
            return DR_OK;
        }
    }

    size_t idx = 0;
    for (PLENTRY entry = du->bufferList; entry != NULL; entry = entry->next, idx++) {
        BOOL isLost = (entry->bufferType == BUFFER_TYPE_LOST);
        shards[idx].data = isLost ? NULL : entry->data;
        shards[idx].size = isLost ? 0 : (size_t)(entry->length > 0 ? entry->length : 0);
        shards[idx].lost = isLost;
        shards[idx].record_start = (entry->bufferType == BUFFER_TYPE_RECORD_START);
    }

    id<MTLSharedEvent> readyEvent = nil;
    uint64_t readyValue = 0;
    void (^releaseBlock)(void) = nil;
    NSArray<id<MTLTexture>> *planes = [_pyrowaveDecoder decodePartialFrameShards:shards
                                                                      shardCount:shardCount
                                                                  criticalShards:(size_t)du->pyrowaveCriticalPackets
                                                                      readyEvent:&readyEvent
                                                                      readyValue:&readyValue
                                                               completionHandler:[self pyroWaveCompletionHandlerWithStartTime:decodeStartTime]
                                                                    releaseBlock:&releaseBlock];

    if (shards != stackShards) {
        free(shards);
    }

    [self enqueueDecodedPyroWavePlanes:planes
                            decodeUnit:du
                            readyEvent:readyEvent
                            readyValue:readyValue
                          releaseBlock:releaseBlock];
    return DR_OK;
}

- (int)submitBorrowedPyroWaveBuffer:(const unsigned char *)data
                              length:(int)length
                          decodeUnit:(PDECODE_UNIT)du
                     decodeStartTime:(CFTimeInterval)decodeStartTime
{
    if ((_videoFormat & VIDEO_FORMAT_MASK_PYROWAVE) == 0) {
        return DR_OK;
    }
    return [self submitPyroWaveBuffer:data
                               length:length
                           decodeUnit:du
                      decodeStartTime:decodeStartTime];
}

// This function must free data for bufferType == BUFFER_TYPE_PICDATA
- (int)submitDecodeBuffer:(unsigned char *)data
                   length:(int)length
               bufferType:(int)bufferType
               decodeUnit:(PDECODE_UNIT)du
          decodeStartTime:(CFTimeInterval)decodeStartTime
{
    void *allocPtr = (bufferType == BUFFER_TYPE_PICDATA) ? data : NULL;
    return [self submitOwnedDecodeBuffer:data
                                  length:length
                                allocPtr:allocPtr
                              bufferType:bufferType
                              decodeUnit:du
                         decodeStartTime:decodeStartTime];
}

// This function must free allocPtr when non-NULL and bufferType == BUFFER_TYPE_PICDATA
- (int)submitOwnedDecodeBuffer:(unsigned char *)data
                        length:(int)length
                      allocPtr:(void *)allocPtr
                    bufferType:(int)bufferType
                    decodeUnit:(PDECODE_UNIT)du
               decodeStartTime:(CFTimeInterval)decodeStartTime
{
    VLDecodeBufferFreeBlock freeBlock = (allocPtr != NULL && bufferType == BUFFER_TYPE_PICDATA) ? freeDetachedAllocBlock : NULL;
    void *freeRefCon = (freeBlock != NULL) ? allocPtr : NULL;
    return [self submitOwnedDecodeBuffer:data
                                  length:length
                               freeBlock:freeBlock
                              freeRefCon:freeRefCon
                              bufferType:bufferType
                              decodeUnit:du
                         decodeStartTime:decodeStartTime];
}

// This function must invoke freeBlock (when non-NULL and bufferType == BUFFER_TYPE_PICDATA)
// either synchronously on early exit or via CMBlockBufferCustomBlockSource.FreeBlock.
- (int)submitOwnedDecodeBuffer:(unsigned char *)data
                        length:(int)length
                     freeBlock:(VLDecodeBufferFreeBlock)freeBlock
                    freeRefCon:(void *)freeRefCon
                    bufferType:(int)bufferType
                    decodeUnit:(PDECODE_UNIT)du
               decodeStartTime:(CFTimeInterval)decodeStartTime
{
    if (_videoFormat & VIDEO_FORMAT_MASK_PYROWAVE) {
        if (bufferType != BUFFER_TYPE_PICDATA && bufferType != BUFFER_TYPE_RECORD_START) {
            // Non-PICDATA buffers are not owned by us.
            return DR_OK;
        }

        int ret = [self submitPyroWaveBuffer:data
                                      length:length
                                  decodeUnit:du
                             decodeStartTime:decodeStartTime];
        vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
        return ret;
    }

    OSStatus status;
    BOOL isProRes = (_videoFormat & VIDEO_FORMAT_MASK_PRORES) != 0;

    // Construct a new format description object each time we receive an IDR frame
    // (for intra-only ProRes, reuse _formatDesc unless HDR mode or HDR10 metadata changed).
    if (du->frameType == FRAME_TYPE_IDR) {
        if (bufferType != BUFFER_TYPE_PICDATA) {
            if (bufferType == BUFFER_TYPE_VPS || bufferType == BUFFER_TYPE_SPS || bufferType == BUFFER_TYPE_PPS) {
                // Add new parameter set into the parameter set array
                if (length > 3) {
                    int startLen = data[2] == 0x01 ? 3 : 4;
                    if (length > startLen) {
                        [_parameterSetBuffers addObject:[NSData dataWithBytes:&data[startLen] length:length - startLen]];
                    }
                }
            }

            // Data is NOT to be freed here. It's a direct usage of the caller's buffer.

            // No frame data to submit for these NALUs
            return DR_OK;
        }

        uint32_t currentHdrVersion = atomic_load_explicit(&_hdrMetadataVersion, memory_order_relaxed);
        BOOL shouldRebuildFormatDesc = !isProRes ||
                                       _formatDesc == NULL ||
                                       _proresFormatHdr != du->hdrActive ||
                                       _proresFormatMetadataVersion != currentHdrVersion;

        if (shouldRebuildFormatDesc) {
            // Create the new format description when we get the first picture data buffer of an IDR frame.
            // This is the only way we know that there is no more CSD for this frame.
            //
            // NB: This logic depends on the fact that we submit all picture data in one buffer!

            // Free the old format description
            if (_formatDesc != NULL) {
                CFRelease(_formatDesc);
                _formatDesc = NULL;
            }

            if (_videoFormat & VIDEO_FORMAT_MASK_H264) {
                // Construct parameter set arrays for the format description
                size_t parameterSetCount = [_parameterSetBuffers count];
                const uint8_t* parameterSetPointers[parameterSetCount];
                size_t parameterSetSizes[parameterSetCount];
                for (int i = 0; i < parameterSetCount; i++) {
                    NSData* parameterSet = _parameterSetBuffers[i];
                    parameterSetPointers[i] = parameterSet.bytes;
                    parameterSetSizes[i] = parameterSet.length;
                }

                Log(LOG_I, @"Constructing new H264 format description");
                status = CMVideoFormatDescriptionCreateFromH264ParameterSets(kCFAllocatorDefault,
                                                                             parameterSetCount,
                                                                             parameterSetPointers,
                                                                             parameterSetSizes,
                                                                             NAL_LENGTH_PREFIX_SIZE,
                                                                             &_formatDesc);
                if (status != noErr) {
                    Log(LOG_E, @"Failed to create H264 format description: %d", (int)status);
                    _formatDesc = NULL;
                }

                LogOnce(LOG_I, @"H264 format description: %@", _formatDesc);

                // Free parameter set buffers after submission
                [_parameterSetBuffers removeAllObjects];
            }
            else if (_videoFormat & VIDEO_FORMAT_MASK_H265) {
                // Construct parameter set arrays for the format description
                size_t parameterSetCount = [_parameterSetBuffers count];
                const uint8_t* parameterSetPointers[parameterSetCount];
                size_t parameterSetSizes[parameterSetCount];
                for (int i = 0; i < parameterSetCount; i++) {
                    NSData* parameterSet = _parameterSetBuffers[i];
                    parameterSetPointers[i] = parameterSet.bytes;
                    parameterSetSizes[i] = parameterSet.length;
                }

                Log(LOG_I, @"Constructing new HEVC format description");

                NSMutableDictionary* videoFormatParams = [[NSMutableDictionary alloc] init];

                if (_contentLightLevelInfo) {
                    [videoFormatParams setObject:_contentLightLevelInfo forKey:(__bridge NSString*)kCMFormatDescriptionExtension_ContentLightLevelInfo];
                }

                if (_masteringDisplayColorVolume) {
                    [videoFormatParams setObject:_masteringDisplayColorVolume forKey:(__bridge NSString*)kCMFormatDescriptionExtension_MasteringDisplayColorVolume];
                }

                status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(kCFAllocatorDefault,
                                                                             parameterSetCount,
                                                                             parameterSetPointers,
                                                                             parameterSetSizes,
                                                                             NAL_LENGTH_PREFIX_SIZE,
                                                                             (__bridge CFDictionaryRef)videoFormatParams,
                                                                             &_formatDesc);

                if (status != noErr) {
                    Log(LOG_E, @"Failed to create HEVC format description: %d", (int)status);
                    _formatDesc = NULL;
                }

                LogOnce(LOG_I, @"HEVC format description: %@", _formatDesc);

                // Free parameter set buffers after submission
                [_parameterSetBuffers removeAllObjects];
            }
            else if (_videoFormat & VIDEO_FORMAT_MASK_AV1) {
                NSData* fullFrameData = [NSData dataWithBytesNoCopy:data length:length freeWhenDone:NO];

                Log(LOG_I, @"Constructing new AV1 format description");
                _formatDesc = [self createAV1FormatDescriptionForIDRFrame:fullFrameData];
            }
            else if (isProRes) {
                _formatDesc = [self createProResFormatDescriptionWithHdr:du->hdrActive];
                _proresFormatHdr = du->hdrActive;
                _proresFormatMetadataVersion = currentHdrVersion;
            }
            else {
                // Unsupported codec!
                abort();
            }

            // Only VideoRecv reads the compressed format. Send scalar layout state
            // to the main thread instead of letting layout retain/release this object.
            if (_formatDesc != NULL) {
                CMVideoDimensions dimensions = CMVideoFormatDescriptionGetDimensions(_formatDesc);
                if (dimensions.width > 0 && dimensions.height > 0) {
                    float newAspectRatio = (float)dimensions.width / (float)dimensions.height;
                    if (fabsf(newAspectRatio - _decodedAspectRatio) > 0.001f) {
                        Log(LOG_I, @"Resolution change detected in IDR frame: %dx%d (aspect ratio %.4f -> %.4f)",
                            dimensions.width, dimensions.height, _decodedAspectRatio, newAspectRatio);
                        _decodedAspectRatio = newAspectRatio;
                        dispatch_async(dispatch_get_main_queue(), ^{
                            self->_streamAspectRatio = newAspectRatio;
                            if ([self->_view respondsToSelector:@selector(setStreamAspectRatio:)]) {
                                self->_view.streamAspectRatio = newAspectRatio;
                            }
                            [self updateDisplayLayerLayout];
                            [[NSNotificationCenter defaultCenter] postNotificationName:@"StreamAspectRatioChanged"
                                                                                object:self
                                                                              userInfo:@{@"aspectRatio": @(newAspectRatio)}];
                        });
                    }
                }
            }
        }
    }

    if (_formatDesc == NULL) {
        // Can't decode if we haven't gotten our parameter sets yet
        vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
        return DR_NEED_IDR;
    }

    if (data == NULL || length <= 0) {
        vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
        return DR_NEED_IDR;
    }

    // Now we're decoding actual frame data here
    CMBlockBufferRef frameBlockBuffer = NULL;

    // H.264 and HEVC formats require NAL prefix fixups from Annex B to length-delimited (AVCC/HVCC)
    if (_videoFormat & (VIDEO_FORMAT_MASK_H264 | VIDEO_FORMAT_MASK_H265)) {
        VLNaluSpan stackNalus[64];
        VLNaluSpan *nalus = stackNalus;
        int naluCapacity = (int)(sizeof(stackNalus) / sizeof(stackNalus[0]));
        int naluCount = 0;
        BOOL oom = NO;

        int searchPos = 2;
        int prevPayloadOffset = 0;
        while (searchPos < length) {
            int oneIdx = vlFindNextStartCodeOneByte(data, length, searchPos);
            if (oneIdx < 0) {
                break;
            }
            int pos3 = oneIdx - 2;
            int scLen = 3;
            int scStart = pos3;
            if (pos3 > prevPayloadOffset && data[pos3 - 1] == 0) {
                scStart = pos3 - 1;
                scLen = 4;
            }
            if (naluCount > 0) {
                nalus[naluCount - 1].payloadLength = scStart - nalus[naluCount - 1].payloadOffset;
            }
            if (naluCount == naluCapacity) {
                int newCap = naluCapacity * 2;
                VLNaluSpan *grown = (nalus == stackNalus)
                    ? (VLNaluSpan *)malloc((size_t)newCap * sizeof(VLNaluSpan))
                    : (VLNaluSpan *)realloc(nalus, (size_t)newCap * sizeof(VLNaluSpan));
                if (grown == NULL) {
                    oom = YES;
                    break;
                }
                if (nalus == stackNalus) {
                    memcpy(grown, stackNalus, (size_t)naluCount * sizeof(VLNaluSpan));
                }
                nalus = grown;
                naluCapacity = newCap;
            }
            int payloadOffset = oneIdx + 1;
            nalus[naluCount].startCodeOffset = scStart;
            nalus[naluCount].payloadOffset = payloadOffset;
            nalus[naluCount].payloadLength = 0;
            nalus[naluCount].startCodeLen = (uint8_t)scLen;
            naluCount++;
            prevPayloadOffset = payloadOffset;
            searchPos = oneIdx + 3;
        }
        if (!oom && naluCount > 0) {
            nalus[naluCount - 1].payloadLength = length - nalus[naluCount - 1].payloadOffset;
        }

        if (oom) {
            if (nalus != stackNalus) {
                free(nalus);
            }
            vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
            return DR_NEED_IDR;
        }

        BOOL canConvertInPlace = (naluCount > 0 && freeBlock != NULL);
        int nonEmptyCount = 0;
        for (int k = 0; k < naluCount; k++) {
            if (nalus[k].payloadLength <= 0) {
                canConvertInPlace = NO;
                continue;
            }
            nonEmptyCount++;
            if (nalus[k].startCodeLen != NAL_LENGTH_PREFIX_SIZE) {
                canConvertInPlace = NO;
            } else if (vlIsParameterSetNalu(_videoFormat, data[nalus[k].payloadOffset])) {
                canConvertInPlace = NO;
            } else if (k > 0 && nalus[k].startCodeOffset != nalus[k - 1].payloadOffset + nalus[k - 1].payloadLength) {
                canConvertInPlace = NO;
            }
        }

        if (nonEmptyCount == 0) {
            if (nalus != stackNalus) {
                free(nalus);
            }
            vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
            return DR_NEED_IDR;
        }

        if (canConvertInPlace) {
            // Fast path: all NALUs are contiguous non-parameter-set slices with 4-byte 00 00 00 01
            // start codes. Overwrite each start code in-place with its big-endian 4-byte length prefix
            // and submit a single contiguous CMBlockBuffer (avoiding per-NALU sub-blocks and VT/XPC flatten copy).
            for (int k = 0; k < naluCount; k++) {
                uint32_t payloadLen = (uint32_t)nalus[k].payloadLength;
                uint8_t *dst = data + nalus[k].startCodeOffset;
                dst[0] = (uint8_t)(payloadLen >> 24);
                dst[1] = (uint8_t)(payloadLen >> 16);
                dst[2] = (uint8_t)(payloadLen >> 8);
                dst[3] = (uint8_t)payloadLen;
            }

            int contiguousStart = nalus[0].startCodeOffset;
            int contiguousLength = (nalus[naluCount - 1].payloadOffset + nalus[naluCount - 1].payloadLength) - contiguousStart;
            if (nalus != stackNalus) {
                free(nalus);
            }

            status = vlCreateOwnedBlockBuffer(data,
                                              (size_t)length,
                                              (size_t)contiguousStart,
                                              (size_t)contiguousLength,
                                              freeBlock,
                                              freeRefCon,
                                              &frameBlockBuffer);
            if (status != noErr) {
                Log(LOG_E, @"CMBlockBufferCreateWithMemoryBlock failed: %d", (int)status);
                vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
                return DR_NEED_IDR;
            }
        } else {
            // Fallback multi-chunk path for 3-byte start codes, non-contiguous padding, or mid-buffer parameter sets.
            CMBlockBufferRef dataBlockBuffer = NULL;
            status = vlCreateOwnedBlockBuffer(data,
                                              (size_t)length,
                                              0,
                                              (size_t)length,
                                              freeBlock,
                                              freeRefCon,
                                              &dataBlockBuffer);
            if (status != noErr) {
                Log(LOG_E, @"CMBlockBufferCreateWithMemoryBlock failed: %d", (int)status);
                if (nalus != stackNalus) {
                    free(nalus);
                }
                vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
                return DR_NEED_IDR;
            }

            // From now on, dataBlockBuffer owns the data pointer and will release it when dereferenced
            status = CMBlockBufferCreateEmpty(NULL, (uint32_t)(nonEmptyCount * 2), 0, &frameBlockBuffer);
            if (status != noErr) {
                Log(LOG_E, @"CMBlockBufferCreateEmpty failed: %d", (int)status);
                CFRelease(dataBlockBuffer);
                if (nalus != stackNalus) {
                    free(nalus);
                }
                return DR_NEED_IDR;
            }

            for (int k = 0; k < naluCount; k++) {
                if (nalus[k].payloadLength <= 0) {
                    continue;
                }
                status = [self appendNaluToFrameBuffer:frameBlockBuffer
                                             dataBlock:dataBlockBuffer
                                         payloadOffset:nalus[k].payloadOffset
                                         payloadLength:nalus[k].payloadLength];
                if (status != noErr) {
                    CFRelease(frameBlockBuffer);
                    CFRelease(dataBlockBuffer);
                    if (nalus != stackNalus) {
                        free(nalus);
                    }
                    return DR_NEED_IDR;
                }
            }

            // frameBlockBuffer retains references to dataBlockBuffer internally
            CFRelease(dataBlockBuffer);
            if (nalus != stackNalus) {
                free(nalus);
            }
        }
    }
    else {
        // For formats that require no length-changing fixups (AV1, ProRes, etc.),
        // wrap the buffer directly as a single contiguous CMBlockBuffer.
        status = vlCreateOwnedBlockBuffer(data,
                                          (size_t)length,
                                          0,
                                          (size_t)length,
                                          freeBlock,
                                          freeRefCon,
                                          &frameBlockBuffer);
        if (status != noErr) {
            Log(LOG_E, @"CMBlockBufferCreateWithMemoryBlock failed: %d", (int)status);
            vlInvokeFreeBlock(freeBlock, freeRefCon, data, length);
            return DR_NEED_IDR;
        }
    }

    // From now on, frameBlockBuffer owns the backing buffer lifetime

    CMSampleBufferRef sampleBuffer;
    CMTime presentationTimeStamp;
    if (self->_renderingBackend == RENDER_AVSB && (_framePacingMode == FramePacingModeLegacy || _framePacingMode == FramePacingModeOff)) {
        presentationTimeStamp = CMTimeMake(du->presentationTimeUs / 1000, 1000);
    } else {
        presentationTimeStamp = CMTimeMake((int64_t)du->rtpTimestamp, 90000);
    }
    // Set the current frame's pts, in RTP 90khz units. We will set the duration
    // later in FrameQueue because it requires the next frame's timestamp.
    CMSampleTimingInfo sampleTiming = {
        .duration = kCMTimeInvalid,
        .presentationTimeStamp = presentationTimeStamp,
        .decodeTimeStamp = kCMTimeInvalid,
    };

    size_t sampleSize = (size_t)length;
    status = CMSampleBufferCreateReady(kCFAllocatorDefault,
                                       frameBlockBuffer,
                                       _formatDesc, 1, 1,
                                       &sampleTiming,
                                       isProRes ? 1 : 0,
                                       isProRes ? &sampleSize : NULL,
                                       &sampleBuffer);
    if (status != noErr) {
        Log(LOG_E, @"CMSampleBufferCreate failed: %d", (int)status);
        CFRelease(frameBlockBuffer);
        return DR_NEED_IDR;
    }

    if (self->_renderingBackend == RENDER_AVSB && (_framePacingMode == FramePacingModeLegacy || _framePacingMode == FramePacingModeOff)) {
        BOOL didEnqueue = NO;
        BOOL needIdr = NO;
        NSError *layerError = nil;

        @synchronized(self->_displayLayerLock) {
            if (appDidEnterBackgroundWithoutPip) {
                atomic_store_explicit(&self->_avsbNeedsRecovery, true, memory_order_release);
                if (!isProRes) {
                    atomic_store_explicit(&self->_avsbAwaitingIdr, true, memory_order_release);
                    atomic_store_explicit(&self->_avsbResetDecoderOnNextIdr, true, memory_order_release);
                }
            } else {
                BOOL needsFlush = [self _displayLayerNeedsFlushLocked];
                BOOL flaggedRecovery = atomic_exchange_explicit(&self->_avsbNeedsRecovery, false, memory_order_acq_rel);
                if (needsFlush || flaggedRecovery) {
                    [self _flushDisplayLayerLocked:NO];
                    if (!isProRes) {
                        atomic_store_explicit(&self->_avsbResetDecoderOnNextIdr, true, memory_order_release);
                        if (du->frameType != FRAME_TYPE_IDR) {
                            atomic_store_explicit(&self->_avsbAwaitingIdr, true, memory_order_release);
                            self->_avsbLastIdrRequestTime = CACurrentMediaTime();
                            needIdr = YES;
                        }
                    }
                }

                BOOL awaitingIdr = NO;
                if (!needIdr && !isProRes && atomic_load_explicit(&self->_avsbAwaitingIdr, memory_order_acquire)) {
                    if (du->frameType == FRAME_TYPE_IDR) {
                        atomic_store_explicit(&self->_avsbAwaitingIdr, false, memory_order_release);
                    } else {
                        awaitingIdr = YES;
                    }
                }

                if (!needIdr && !awaitingIdr) {
                    CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, true);
                    if (attachments && CFArrayGetCount(attachments) > 0) {
                        CFMutableDictionaryRef dict = (CFMutableDictionaryRef)CFArrayGetValueAtIndex(attachments, 0);
                        if (_framePacingMode == FramePacingModeOff) {
                            CFDictionarySetValue(dict, kCMSampleAttachmentKey_DisplayImmediately, kCFBooleanTrue);
                        }
                        if (!isProRes) {
                            CFDictionarySetValue(dict,
                                                 kCMSampleAttachmentKey_NotSync,
                                                 (du->frameType == FRAME_TYPE_IDR) ? kCFBooleanFalse : kCFBooleanTrue);
                        }
                    }

                    if (!isProRes &&
                        du->frameType == FRAME_TYPE_IDR &&
                        atomic_exchange_explicit(&self->_avsbResetDecoderOnNextIdr, false, memory_order_acq_rel)) {
                        CMSetAttachment(sampleBuffer,
                                        kCMSampleBufferAttachmentKey_ResetDecoderBeforeDecoding,
                                        kCFBooleanTrue,
                                        kCMAttachmentMode_ShouldNotPropagate);
                    }

                    [self _enqueueSampleBufferLocked:sampleBuffer];
                    didEnqueue = YES;

                    if ([self _displayLayerNeedsFlushLocked]) {
                        layerError = [self _displayLayerErrorLocked];
                        [self _flushDisplayLayerLocked:NO];
                        if (!isProRes) {
                            atomic_store_explicit(&self->_avsbAwaitingIdr, true, memory_order_release);
                            atomic_store_explicit(&self->_avsbResetDecoderOnNextIdr, true, memory_order_release);
                            self->_avsbLastIdrRequestTime = CACurrentMediaTime();
                            needIdr = YES;
                        }
                    }
                }
            }
        }

        if (layerError != nil) {
            Log(LOG_E, @"AVSB display layer entered failed state after enqueue: %@", layerError);
        }

        if (needIdr) {
            CFRelease(frameBlockBuffer);
            CFRelease(sampleBuffer);
            return DR_NEED_IDR;
        }

        if (didEnqueue && du->frameType == FRAME_TYPE_IDR && (!isProRes || !self->_firstFrameShown)) {
            self->_firstFrameShown = YES;
            dispatch_block_t showBlock = ^{
                // Ensure the layer is visible now
                self->_displayLayer.hidden = NO;

                // Tell our parent VC to hide the progress indicator
                [self->_callbacks videoContentShown];
            };
            if ([NSThread isMainThread]) {
                showBlock();
            } else {
                dispatch_async(dispatch_get_main_queue(), showBlock);
            }
        }
    } else {
        if (!isProRes && du->frameType != FRAME_TYPE_IDR &&
            atomic_load_explicit(&_decompressionSessionNeedsReset, memory_order_acquire)) {
            CFRelease(frameBlockBuffer);
            CFRelease(sampleBuffer);
            return DR_NEED_IDR;
        }
        OSStatus decodeStatus = [self decodeFrameWithSampleBuffer:sampleBuffer
                                                      frameNumber:du->frameNumber
                                                        frameType:du->frameType
                                                  decodeStartTime:decodeStartTime];
        if (decodeStatus != noErr) {
            CFRelease(frameBlockBuffer);
            CFRelease(sampleBuffer);
            return DR_NEED_IDR;
        }
    }

    // Dereference the buffers
    CFRelease(frameBlockBuffer);
    CFRelease(sampleBuffer);

    return DR_OK;
}

- (OSStatus)decodeFrameWithSampleBuffer:(CMSampleBufferRef)sampleBuffer
                            frameNumber:(int)frameNumber
                              frameType:(int)frameType
                        decodeStartTime:(CFTimeInterval)decodeStartTime {
    if (self->_appInBackground && appDidEnterBackgroundWithoutPip) {
        return noErr;
    }

    CMVideoFormatDescriptionRef frameFormat = CMSampleBufferGetFormatDescription(sampleBuffer);
    // ARC captures a strong owner in the output handler and its queued work.
    // A later IDR may replace _formatDesc before this frame reaches _vtq.
    id frameFormatOwner = (__bridge id)frameFormat;
    // Synchronize access to decompression session creation/submission without ever invalidating synchronously under the lock.
    @synchronized(self) {
        // Check if we need to create/recreate the decompression session.
        // ProRes is intra-only (every frame is IDR), so reuse the session unless format changed;
        // for H.264/HEVC/AV1, also reuse across healthy IDRs unless format changed or a prior decode errored.
        BOOL isProRes = (self->_videoFormat & VIDEO_FORMAT_MASK_PRORES) != 0;
        BOOL needsReset = atomic_load_explicit(&_decompressionSessionNeedsReset, memory_order_acquire);
        BOOL invalidated = atomic_load_explicit(&_decompressionSessionInvalidated, memory_order_acquire);
        BOOL needsNewSession = (_decompressionSession == nil || invalidated || (!isProRes && frameType == FRAME_TYPE_IDR && needsReset));

        // Also check if the session might have been invalidated by iOS during background or format changed
        if (!needsNewSession && _decompressionSession != nil) {
            Boolean isValid = VTDecompressionSessionCanAcceptFormatDescription(_decompressionSession, frameFormat);
            if (!isValid) {
                Log(LOG_W, @"Decompression session is invalid, needs recreation");
                needsNewSession = YES;
            }
        }

        if (needsNewSession) {
            [self setupDecompressionSessionForFormatDescription:frameFormat];
        }

        if (_decompressionSession == nil) {
            Log(LOG_E, @"Failed to create decompression session");
            return kVTInvalidSessionErr;
        }

        uint64_t sessionGeneration = atomic_load_explicit(&_decompressionSessionGeneration, memory_order_acquire);
        OSStatus status = VTDecompressionSessionDecodeFrameWithOutputHandler(
            _decompressionSession,
            sampleBuffer,
            kVTDecodeFrame_EnableAsynchronousDecompression,
            NULL,
            ^(OSStatus status, VTDecodeInfoFlags infoFlags, CVImageBufferRef _Nullable imageBuffer, CMTime presentationTimestamp, CMTime presentationDuration) {
                (void)infoFlags;
                if (atomic_load_explicit(&self->_decompressionSessionGeneration, memory_order_acquire) != sessionGeneration) {
                    return;
                }
                if (status != noErr || !imageBuffer) {
                    bool alreadyNeedsReset = atomic_exchange_explicit(&self->_decompressionSessionNeedsReset, true, memory_order_acq_rel);
                    if (status == kVTInvalidSessionErr) {
                        atomic_store_explicit(&self->_decompressionSessionInvalidated, true, memory_order_release);
                    }
                    NSError *error = [NSError errorWithDomain:NSOSStatusErrorDomain code:status userInfo:nil];
                    Log(LOG_E, @"Decompression session error: %@", error);
                    if (!alreadyNeedsReset) {
                        LiRequestIdrFrame(); // Request a single IDR to restart the stream without flooding
                    }
                    return;
                }

                // Retain the output buffer without copying pixels.
                CVPixelBufferRef pixelBuffer = CVPixelBufferRetain((CVPixelBufferRef)imageBuffer);

                if (self->_renderingBackend == RENDER_METAL && self->_frameInterpolator == nil) {
                    int queuedFrameType = isProRes ? FRAME_TYPE_PFRAME : frameType;
                    Frame *frame = [[Frame alloc] initWithPixelBufffer:pixelBuffer frameNumber:frameNumber frameType:queuedFrameType pts:presentationTimestamp];
                    [frame setFormatDesc:(__bridge CMVideoFormatDescriptionRef)frameFormatOwner];
                    [self _enqueueDecodedFrame:frame recordDecodeTime:YES decodeStartTime:decodeStartTime];
                    return;
                }

                dispatch_async(self->_vtq, ^{
                    Frame *frame = nil;
                    if (self->_renderingBackend == RENDER_AVSB) {
                        if (self->_formatDescImageBuffer == NULL || !CMVideoFormatDescriptionMatchesImageBuffer(self->_formatDescImageBuffer, pixelBuffer)) {
                            CMVideoFormatDescriptionRef imageFormat = NULL;
                            OSStatus res = CMVideoFormatDescriptionCreateForImageBuffer(kCFAllocatorDefault, pixelBuffer, &imageFormat);
                            if (res != noErr) {
                                Log(LOG_E, @"Failed to create video format description from imageBuffer: %d", (int)res);
                                CVPixelBufferRelease(pixelBuffer);
                                return;
                            }
                            if (self->_formatDescImageBuffer != NULL) {
                                CFRelease(self->_formatDescImageBuffer);
                            }
                            self->_formatDescImageBuffer = imageFormat;
                        }

                        CMSampleBufferRef sampleBufferOut = NULL;
                        CMSampleTimingInfo timing = {kCMTimeInvalid, presentationTimestamp, presentationDuration};
                        OSStatus err = CMSampleBufferCreateReadyWithImageBuffer(kCFAllocatorDefault, pixelBuffer, self->_formatDescImageBuffer, &timing, &sampleBufferOut);
                        CVPixelBufferRelease(pixelBuffer); // The sample buffer retains its image.
                        if (err != noErr) {
                            Log(LOG_E, @"Error creating sample buffer for decompressed image buffer %d", (int)err);
                            return;
                        }
                        // Frame adopts the create reference to sampleBufferOut.
                        frame = [[Frame alloc] initWithSampleBuffer:sampleBufferOut frameNumber:frameNumber frameType:frameType];
                    } else {
                        // Frame adopts the retained pixelBuffer.
                        // ProRes is intra-only so dropping stale queued frames never breaks decoding.
                        int queuedFrameType = isProRes ? FRAME_TYPE_PFRAME : frameType;
                        frame = [[Frame alloc] initWithPixelBufffer:pixelBuffer frameNumber:frameNumber frameType:queuedFrameType pts:presentationTimestamp];
                        [frame setFormatDesc:(__bridge CMVideoFormatDescriptionRef)frameFormatOwner];
                        [self _notifyFirstFrameShownIfNeeded];
                    }

                    FrameInterpolator *interpolator = self->_frameInterpolator;
                    if (interpolator != nil && appDidEnterBackgroundWithoutPip) {
                        if (!self->_frameInterpolationPaused) {
                            self->_frameInterpolationPaused = YES;
                            [interpolator setPaused:YES];
                        }
                    }
                    else if (interpolator != nil) {
                        if (self->_frameInterpolationPaused) {
                            self->_frameInterpolationPaused = NO;
                            [interpolator setPaused:NO];
                        }
                        [interpolator processFrame:frame completion:^(NSArray *frames) {
                            dispatch_async(self->_vtq, ^{
                                if (self->_frameInterpolator != interpolator) {
                                    return;
                                }

                                int framesDropped = 0;
                                for (Frame *outputFrame in (NSArray<Frame *> *)frames) {
                                    framesDropped += [self->_frameQueue enqueue:outputFrame withSlackSize:3];
                                }

                                if (!self->_appInBackground) {
                                    static PlotMetrics frameQueueMetrics = {};
                                    [[ImGuiPlots sharedInstance] observeFloatReturnMetrics:PLOT_QUEUED_FRAMES value:[self->_frameQueue count] plotMetrics:&frameQueueMetrics];
                                    [self safeCopyMetricsTo:&self->_frameQueueMetrics from:&frameQueueMetrics];

                                    [[ImGuiPlots sharedInstance] observeFloat:PLOT_DROPPED value:framesDropped];

                                    CFTimeInterval prevHostPts = 0.0;
                                    os_unfair_lock_lock(&self->_metricsLock);
                                    prevHostPts = self->_lastHostFramePts;
                                    if (frame.pts > prevHostPts) {
                                        self->_lastHostFramePts = frame.pts;
                                    }
                                    os_unfair_lock_unlock(&self->_metricsLock);
                                    if (prevHostPts > 0.0 && frame.pts > prevHostPts) {
                                        [[ImGuiPlots sharedInstance] observeFloat:PLOT_HOST_FRAMETIME value:(frame.pts - prevHostPts) * 1000.0];
                                    }

                                    static PlotMetrics decodeMetrics = {};
                                    [[ImGuiPlots sharedInstance] observeFloatReturnMetrics:PLOT_DECODE value:(CACurrentMediaTime() - decodeStartTime) * 1000.0 plotMetrics:&decodeMetrics];
                                    [self safeCopyMetricsTo:&self->_decodeMetrics from:&decodeMetrics];
                                }
                            });
                        }];
                        return;
                    }

                    [self _enqueueDecodedFrame:frame recordDecodeTime:YES decodeStartTime:decodeStartTime];
                });
            });

        return status;
    }
}

- (void)setHdrMode:(BOOL)enabled {
    SS_HDR_METADATA hdrMetadata;

    BOOL hasMetadata = enabled && LiGetHdrMetadata(&hdrMetadata);
    BOOL metadataChanged = NO;

    if (hasMetadata && hdrMetadata.displayPrimaries[0].x != 0 && hdrMetadata.maxDisplayLuminance != 0) {
        // This data is all in big-endian
        struct {
            vector_ushort2 primaries[3];
            vector_ushort2 white_point;
            uint32_t luminance_max;
            uint32_t luminance_min;
        } __attribute__((packed, aligned(4))) mdcv;

        // mdcv is in GBR order while SS_HDR_METADATA is in RGB order
        mdcv.primaries[0].x = __builtin_bswap16(hdrMetadata.displayPrimaries[1].x);
        mdcv.primaries[0].y = __builtin_bswap16(hdrMetadata.displayPrimaries[1].y);
        mdcv.primaries[1].x = __builtin_bswap16(hdrMetadata.displayPrimaries[2].x);
        mdcv.primaries[1].y = __builtin_bswap16(hdrMetadata.displayPrimaries[2].y);
        mdcv.primaries[2].x = __builtin_bswap16(hdrMetadata.displayPrimaries[0].x);
        mdcv.primaries[2].y = __builtin_bswap16(hdrMetadata.displayPrimaries[0].y);

        mdcv.white_point.x = __builtin_bswap16(hdrMetadata.whitePoint.x);
        mdcv.white_point.y = __builtin_bswap16(hdrMetadata.whitePoint.y);

        // These luminance values are in 10000ths of a nit
        mdcv.luminance_max = __builtin_bswap32((uint32_t)hdrMetadata.maxDisplayLuminance * 10000);
        mdcv.luminance_min = __builtin_bswap32(hdrMetadata.minDisplayLuminance);

        NSData* newMdcv = [NSData dataWithBytes:&mdcv length:sizeof(mdcv)];
        if (_masteringDisplayColorVolume == nil || ![newMdcv isEqualToData:_masteringDisplayColorVolume]) {
            _masteringDisplayColorVolume = newMdcv;
            metadataChanged = YES;

            Log(LOG_I, @"HDR Mastering Display Color Volume: G(%d,%d) B(%d,%d) R(%d,%d) white point(%d,%d) luminance (%d,%d)",
                mdcv.primaries[0].x, mdcv.primaries[0].y,
                mdcv.primaries[1].x, mdcv.primaries[1].y,
                mdcv.primaries[2].x, mdcv.primaries[2].y,
                mdcv.white_point.x, mdcv.white_point.y,
                mdcv.luminance_max, mdcv.luminance_min);
        }
    }
    else if (_masteringDisplayColorVolume != nil) {
        _masteringDisplayColorVolume = nil;
        metadataChanged = YES;
    }

    if (hasMetadata && hdrMetadata.maxContentLightLevel != 0 && hdrMetadata.maxFrameAverageLightLevel != 0) {
        // This data is all in big-endian
        struct {
            uint16_t max_content_light_level;
            uint16_t max_frame_average_light_level;
        } __attribute__((packed, aligned(2))) cll;

        cll.max_content_light_level = __builtin_bswap16(hdrMetadata.maxContentLightLevel);
        cll.max_frame_average_light_level = __builtin_bswap16(hdrMetadata.maxFrameAverageLightLevel);

        NSData* newCll = [NSData dataWithBytes:&cll length:sizeof(cll)];
        if (_contentLightLevelInfo == nil || ![newCll isEqualToData:_contentLightLevelInfo]) {
            _contentLightLevelInfo = newCll;
            metadataChanged = YES;

            Log(LOG_I, @"HDR maxCLL: %d maxFALL: %d",
                cll.max_content_light_level, cll.max_frame_average_light_level);
        }
    }
    else if (_contentLightLevelInfo != nil) {
        _contentLightLevelInfo = nil;
        metadataChanged = YES;
    }

    // If the metadata changed, request an IDR frame to re-create the CMVideoFormatDescription
    if (metadataChanged) {
        atomic_fetch_add_explicit(&_hdrMetadataVersion, 1, memory_order_relaxed);
        LiRequestIdrFrame();
    }
}

- (void)safeCopyMetricsTo:(PlotMetrics *)dst from:(PlotMetrics *)src {
    if (dst != nil && src != nil) {
        os_unfair_lock_lock(&_metricsLock);
        memcpy(dst, src, sizeof(PlotMetrics));
        os_unfair_lock_unlock(&_metricsLock);
    }
}

- (void)getAllStats:(video_stats_t *)stats {
    if (_renderingBackend == RENDER_METAL) {
        stats->renderingBackendString = [NSString stringWithFormat:@"Metal, colorspace: %@", [MetalVideoRenderer currentColorSpace]];
    } else {
        stats->renderingBackendString = @"AVSampleBuffer";
    }

    os_unfair_lock_lock(&_metricsLock);
    memcpy(&stats->decodeMetrics, &_decodeMetrics, sizeof(PlotMetrics));
    memcpy(&stats->frameQueueMetrics, &_frameQueueMetrics, sizeof(PlotMetrics));
    os_unfair_lock_unlock(&_metricsLock);
    [_frameQueue.frameDropMetrics copyMetrics:&stats->frameDropMetrics];
}

- (uint64_t)renderedInterpolatedFrameCount {
    return atomic_load_explicit(&_renderedInterpolatedFrameCount, memory_order_relaxed);
}

// When streaming lower framerate content on a ProMotion display, the screen refresh rate can be
// reduced, optimizing battery life. Not currently used, it doesn't seem as reliable as I'd like.
- (void)optimizeRefreshRate {
    static NSArray<NSNumber *> *supportedRates;
    static dispatch_once_t onceToken;
    static int lastTargetRate = 0;
    int targetRate = (int)_maxRefreshRate;

    if (_maxRefreshRate <= 60 || _maxRefreshRate == 90) {
        return;
    }

    dispatch_once(&onceToken, ^{
        // https://developer.apple.com/documentation/quartzcore/optimizing-promotion-refresh-rates-for-iphone-13-pro-and-ipad-pro?language=objc
        UIDevice *device = [UIDevice currentDevice];
        if (device.userInterfaceIdiom == UIUserInterfaceIdiomPad) {
            supportedRates = @[@24, @30, @40, @60, @120];
        }
        else if (device.userInterfaceIdiom == UIUserInterfaceIdiomPhone) {
            supportedRates = @[@10, @12, @15, @16, @20, @24, @30, @40, @48, @60, @80, @120];
        }
        else {
            supportedRates = @[@30, @60];
        }
    });

    CFTimeInterval streamFps = [_frameQueue estimatedFramerate];
    if (streamFps > _maxRefreshRate) {
        streamFps = _maxRefreshRate;
    }

    for (NSNumber *r in supportedRates) {
        NSInteger rate = r.integerValue;
        if (rate >= (int)streamFps) {
            targetRate = (int)rate;
            break;
        }
    }

    if (targetRate == lastTargetRate) {
        return;
    }
    lastTargetRate = targetRate;

    Log(LOG_I, @"optimizeRefreshRate: new rate %d Hz based on streamFps of %.2f fps", targetRate, streamFps);

    if (@available(iOS 15.0, tvOS 15.0, *)) {
        _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(targetRate, _maxRefreshRate, targetRate);
    }
    else {
        _displayLink.preferredFramesPerSecond = targetRate;
    }
}

- (void)pauseForBackground {
    atomic_store_explicit(&_avsbNeedsRecovery, true, memory_order_release);
    if (_renderingBackend == RENDER_AVSB) {
        BOOL isProRes = (_videoFormat & VIDEO_FORMAT_MASK_PRORES) != 0;
        BOOL directSubmitMode = (_framePacingMode == FramePacingModeLegacy || _framePacingMode == FramePacingModeOff);
        if (directSubmitMode && !isProRes) {
            atomic_store_explicit(&_avsbAwaitingIdr, true, memory_order_release);
            atomic_store_explicit(&_avsbResetDecoderOnNextIdr, true, memory_order_release);
        }
        @synchronized(_displayLayerLock) {
            [self _flushDisplayLayerLocked:NO];
        }
        dispatch_block_t pauseBlock = ^{
            if (self->_displayLink) {
                self->_displayLink.paused = YES;
            }
        };
        if ([NSThread isMainThread]) {
            pauseBlock();
        } else {
            dispatch_async(dispatch_get_main_queue(), pauseBlock);
        }
    }
}

- (void)resetFramePacing {
    _appInBackground = NO;
    if (_renderingBackend == RENDER_AVSB) {
        [self _recoverAVSBDisplayLayerAndRequestIdr:YES];
        if (_displayLink) {
            [self restartDisplayLinkForInterpolationEnabled:self->_frameInterpolator.isEnabled];
        }
    } else if (_renderingBackend == RENDER_METAL) {
        [self invalidateDecompressionSession];
        if ((_videoFormat & VIDEO_FORMAT_MASK_PRORES) == 0) {
            atomic_store_explicit(&_decompressionSessionNeedsReset, true, memory_order_release);
        }
        LiRequestIdrFrame();
    }
}

@end
