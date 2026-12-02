//
//  VideoDecoderRenderer.h
//  Moonlight
//
//  Created by Cameron Gutman on 10/18/14.
//  Copyright (c) 2014 Moonlight Stream. All rights reserved.
//

@import AVFoundation;

#import "ConnectionCallbacks.h"
#import "FrameQueue.h"
#import "Plot.h"

#include "Limelight.h"

typedef void (*VLDecodeBufferFreeBlock)(void *refCon, void *doomedMemoryBlock, size_t sizeInBytes);

@interface VideoDecoderRenderer : NSObject

@property (atomic, readonly) PlotMetrics decodeMetrics;
@property (atomic, readonly) PlotMetrics frameQueueMetrics;
@property (atomic, assign) bool needRequeuing;
@property (nonatomic, strong) FrameQueue* frameQueue;
@property (atomic, readonly) int32_t queueSize;

@property (nonatomic, strong, readonly) AVSampleBufferDisplayLayer *displayLayer;

- (id)initWithView:(UIView*)view callbacks:(id<ConnectionCallbacks>)callbacks streamAspectRatio:(float)aspectRatio;

- (void)setupWithVideoFormat:(int)videoFormat width:(int)videoWidth height:(int)videoHeight frameRate:(int)frameRate fullRange:(BOOL)fullRange request10BitCodec:(BOOL)enableHdr;

- (void)renderFrame:(Frame *)frame atTime:(CMTime)targetTime;
- (void)cleanup;
- (void)setHdrMode:(BOOL)enabled;
- (void)safeCopyMetricsTo:(PlotMetrics *)dst from:(PlotMetrics *)src;
- (void)getAllStats:(video_stats_t *)stats;
- (uint64_t)renderedInterpolatedFrameCount;
- (void)optimizeRefreshRate;
- (void)pauseForBackground;
- (void)resetFramePacing;

- (int)submitDecodeBuffer:(unsigned char *)data
                   length:(int)length
               bufferType:(int)bufferType
               decodeUnit:(PDECODE_UNIT)du
          decodeStartTime:(CFTimeInterval)decodeStartTime;

- (int)submitOwnedDecodeBuffer:(unsigned char *)data
                        length:(int)length
                      allocPtr:(void *)allocPtr
                    bufferType:(int)bufferType
                    decodeUnit:(PDECODE_UNIT)du
               decodeStartTime:(CFTimeInterval)decodeStartTime;

- (int)submitOwnedDecodeBuffer:(unsigned char *)data
                        length:(int)length
                     freeBlock:(VLDecodeBufferFreeBlock)freeBlock
                    freeRefCon:(void *)freeRefCon
                    bufferType:(int)bufferType
                    decodeUnit:(PDECODE_UNIT)du
               decodeStartTime:(CFTimeInterval)decodeStartTime;

- (int)submitBorrowedPyroWaveBuffer:(const unsigned char *)data
                              length:(int)length
                          decodeUnit:(PDECODE_UNIT)du
                     decodeStartTime:(CFTimeInterval)decodeStartTime;

- (int)submitPartialPyroWaveDecodeUnit:(PDECODE_UNIT)du
                       decodeStartTime:(CFTimeInterval)decodeStartTime;

- (OSStatus)decodeFrameWithSampleBuffer:(CMSampleBufferRef)sampleBuffer
                            frameNumber:(int)frameNumber
                              frameType:(int)frameType
                        decodeStartTime:(CFTimeInterval)decodeStartTime;

- (void)invalidateDecompressionSession;
+ (void)setFrameInterpolationEnabled:(bool)enabled;
+ (void)startOrRestartFrameInterpolation;
+ (void)stopFrameInterpolation;

@end
