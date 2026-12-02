//
//  MetalViewController.m
//
//  Created by Andy Grundman.
//  Ported to VoidLink by Acaki.
//  Copyright (c) 2025 Moonlight Stream. All rights reserved.
//

#import "MetalViewController.h"
#import "VoidLink-Swift.h"
#import "FrameQueue.h"
#import "ImGuiRenderer.h"
#import "MetalVideoRenderer.h"

@implementation MetalViewController {
    FrameQueue *_frameQueue;
    float _framerate;
    FramePacingMode _framePacingMode;
    TemporarySettings* _currentSettings;
    MetalView *_metalView;
    MetalVideoRenderer *_renderer;
    MetricsHandler _metricsHandler;
    CADisplayLink *_displayLink;
    BOOL _frameSlotAcquired;
    NSCondition *_pauseCondition;
    BOOL _isPaused;
    BOOL _isShuttingDown;
}

- (nonnull instancetype)initWithFrame:(CGRect)bounds framerate:(float)framerate settings:(TemporarySettings* )settings metricsHandler:(MetricsHandler)metricsHandler {
    self = [super init];
    if (self) {
        _bounds = bounds;
        _frameQueue = [FrameQueue sharedInstance];
        _framerate = framerate;
        _framePacingMode = (FramePacingMode)[settings.framePacingMode integerValue];
        _currentSettings = settings;
        _metricsHandler = metricsHandler;
        _pauseCondition = [[NSCondition alloc] init];
    }
    return self;
}

- (void)loadView {
    self.view = [[MetalView alloc] initWithFrame:_bounds];
    Log(LOG_I, @"[MetalViewController] created MetalView %@", (MetalView *)self.view);
}

- (void)viewDidLoad {
    [super viewDidLoad];

    __block MetalView *view = (MetalView *)self.view;
    if (!view) {
        Log(LOG_E, @"The view attached to MetalViewController isn't a MetalView.");
        return;
    }
    _metalView = view;
    _metalView.delegate = self;
    _metalView.framerate = _framerate;

    // Select the device to render with.
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        Log(LOG_E, @"Metal isn't supported on this device.");
        self.view = [[UIView alloc] initWithFrame:self.view.frame];
        return;
    }
    view.metalLayer.device = device;

    // Determine supported pixel format before initializing renderer
    MTLPixelFormat pixelFormat;
    if (_currentSettings.enableHdr) {
        if ([MetalVideoRenderer supportsBGRA10XRForDevice:device]) {
            pixelFormat = MTLPixelFormatBGRA10_XR;
            Log(LOG_I, @"HDR enabled, using BGRA10_XR pixel format");
        } else {
            pixelFormat = MTLPixelFormatRGBA16Float;
            Log(LOG_I, @"HDR enabled, BGRA10_XR unavailable, using RGBA16Float pixel format");
        }
    } else {
        pixelFormat = MTLPixelFormatBGRA8Unorm;
        Log(LOG_I, @"HDR disabled, using BGRA8Unorm pixel format");
    }

    // Initialize the renderer.
    MetalVideoRenderer *renderer = [[MetalVideoRenderer alloc] initWithMetalDevice:device
                                                               drawablePixelFormat:pixelFormat
                                                                         settings:_currentSettings];
    if (!renderer) {
        Log(LOG_E, @"The renderer couldn't be initialized.");
        return;
    }
    self->_renderer = renderer;
    Log(LOG_I, @"[MetalViewController] viewDidLoad, created renderer: %@", renderer);

    // Initialize the renderer-dependent view properties.
    view.metalLayer.pixelFormat = renderer.colorPixelFormat;
    view.metalLayer.maximumDrawableCount = (_framePacingMode == FramePacingModeOff) ? 2 : 3;
    CGColorSpaceRef initialColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceITUR_709);
    if (initialColorSpace) {
        view.metalLayer.colorspace = initialColorSpace;
        CGColorSpaceRelease(initialColorSpace);
    }

    // We need a no-op displaylink timer or iOS can decide to run at 60fps
    // The overhead from this should be minimal.
    _displayLink = [CADisplayLink displayLinkWithTarget:self selector:@selector(displayLinkHandler:)];
    if (@available(iOS 15.0, tvOS 15.0, *)) {
        _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(_framerate, _framerate, _framerate);
    } else {
        _displayLink.preferredFramesPerSecond = _framerate;
    }
    [_displayLink addToRunLoop:[NSRunLoop currentRunLoop] forMode:NSRunLoopCommonModes];
}

- (void)displayLinkHandler:(CADisplayLink *)link {
    // Rendering does not use DisplayLink, this exists to fool iOS into keeping us running at the desired framerate
}

- (void)waitToRenderTo:(nonnull CAMetalLayer *)layer {
    [_pauseCondition lock];
    while (_isPaused && !_isShuttingDown && ![NSThread currentThread].isCancelled) {
        [_pauseCondition waitUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.25]];
    }
    BOOL shuttingDown = _isShuttingDown || [NSThread currentThread].isCancelled;
    [_pauseCondition unlock];

    if (shuttingDown) {
        _frameSlotAcquired = NO;
        if (![NSThread currentThread].isCancelled) {
            usleep(5000);
        }
        return;
    }

    // Snapshot into a strong local: shutdown (main thread) can nil _renderer while
    // the render thread is inside this method.
    MetalVideoRenderer *renderer = _renderer;

    // Skip waiting when renderer is paused or gone
    if (!renderer || renderer.isStopping) {
        _frameSlotAcquired = NO;
        usleep(5000);
        return;
    }

    if (@available(iOS 13.0, *)) {
        _frameSlotAcquired = [renderer waitToRenderTo:layer];
    }

    if (_frameSlotAcquired) {
        [_frameQueue waitForEnqueue];
        if (_isShuttingDown || [NSThread currentThread].isCancelled || renderer.isStopping || _renderer != renderer) {
            [renderer releaseFrameSlot];
            _frameSlotAcquired = NO;
        }
    }
}

/// Draw frame (used by manual loop)
- (void)renderTo:(nonnull CAMetalLayer *)layer {
    if (!_frameSlotAcquired) {
        return;
    }
    _frameSlotAcquired = NO;
    // Snapshot for the same reason as in waitToRenderTo
    MetalVideoRenderer *renderer = _renderer;
    if (!renderer) {
        return;
    }
    if (_isShuttingDown || [NSThread currentThread].isCancelled || renderer.isStopping) {
        // When paused or shutting down, release the in-flight slot and let waitToRenderTo: park.
        [renderer releaseFrameSlot];
        return;
    }

    // waitToRenderTo: already waited on [_frameQueue waitForEnqueue], so dequeue immediately without polling.
    Frame *frame = [_frameQueue dequeue];
    if (!frame) {
        [renderer releaseFrameSlot];
        return;
    }

    if (_framePacingMode == FramePacingModeOff || _frameQueue.latestFrameOnly) {
        while (!renderer.isStopping && !_isShuttingDown && ![NSThread currentThread].isCancelled) {
            Frame *newer = [_frameQueue dequeue];
            if (!newer) {
                break;
            }
            if (frame.releaseBlock) {
                frame.releaseBlock();
                frame.releaseBlock = nil;
            }
            frame.metalPlanes = nil;
            frame.metalReadyEvent = nil;
            frame.metalReadyValue = 0;
            frame = newer;
        }
        if (renderer.isStopping || _isShuttingDown || [NSThread currentThread].isCancelled) {
            if (frame.releaseBlock) {
                frame.releaseBlock();
                frame.releaseBlock = nil;
            }
            frame.metalPlanes = nil;
            frame = nil;
            [renderer releaseFrameSlot];
            return;
        }
    }

    [renderer renderFrame:frame toLayer:layer];
    frame = nil;
}

- (void)drawableResize:(CGSize)size {
    [_renderer drawableResize:size];
}

- (void)pauseRendering {
    [_pauseCondition lock];
    _isPaused = YES;
    [_pauseCondition unlock];

    if (_displayLink) {
        _displayLink.paused = YES;
    }
    if (_renderer) {
        _renderer.isStopping = YES;
    }
    [_frameQueue clear];
    Log(LOG_I, @"[MetalViewController] Rendering paused");
}

- (void)resumeRendering {
    [_frameQueue clear];
    if (_renderer) {
        _renderer.isStopping = NO;
    }

    [_pauseCondition lock];
    _isPaused = NO;
    [_pauseCondition broadcast];
    [_pauseCondition unlock];

    if (_displayLink) {
        _displayLink.paused = NO;
    }
    Log(LOG_I, @"[MetalViewController] Rendering resumed");
}

- (void)viewDidDisappear:(BOOL)animated {
    [super viewDidDisappear:animated];

    Log(LOG_I, @"[MetalViewController] viewDidDisappear");

    [self shutdown];
}

- (void)shutdown {
    [_pauseCondition lock];
    _isPaused = NO;
    _isShuttingDown = YES;
    [_pauseCondition broadcast];
    [_pauseCondition unlock];

    if (_displayLink) {
        [_displayLink invalidate];
        _displayLink = nil;
    }

    // Stop rendering and join the render thread before tearing down the renderer so
    // an acquired semaphore slot can always be returned cleanly.
    if (_renderer) {
        _renderer.isStopping = YES;
    }

    if (_metalView) {
        [_metalView shutdown];
        _metalView.delegate = nil;
        _metalView = nil;
    }

    if (_renderer) {
        [_renderer shutdown];
        _renderer = nil;
    }
}

#if TARGET_OS_IOS
// Hides the Home indicator button automatically.
- (BOOL)prefersHomeIndicatorAutoHidden {
    return YES;
}
#endif

@end
