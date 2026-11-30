#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

@protocol MTLSharedEvent;
@protocol MTLTexture;

@interface Frame : NSObject
@property (nonatomic) int frameNumber;
@property (nonatomic) int frameType;
@property (nonatomic) BOOL isInterpolated;
@property (nonatomic) CFTimeInterval decodedAt;
@property (nonatomic) CMTime pts90;
@property (nonatomic) CMTime duration90;
@property (nonatomic, assign) CMVideoFormatDescriptionRef formatDesc;
@property (nonatomic) CMSampleBufferRef sampleBuffer;
@property (nonatomic) CVPixelBufferRef pixelBuffer;
@property (nonatomic, readonly) CVPixelBufferRef imageBuffer;
@property (nonatomic, strong, nullable) NSArray<id<MTLTexture>> *metalPlanes;
@property (nonatomic, strong, nullable) id<MTLSharedEvent> metalReadyEvent;
@property (nonatomic) uint64_t metalReadyValue;
@property (nonatomic) size_t metalWidth;
@property (nonatomic) size_t metalHeight;
@property (nonatomic) int metalColorSpace;
@property (nonatomic) BOOL metalFullRange;
@property (nonatomic) BOOL metalIsHdr;
@property (nonatomic) BOOL metalIs10Bit;
@property (nonatomic, copy, nullable) void (^releaseBlock)(void);

- (instancetype)initWithPixelBufffer:(CVPixelBufferRef)pixelBuffer frameNumber:(int)frameNumber frameType:(int)frameType pts:(CMTime)pts;
- (instancetype)initWithSampleBuffer:(CMSampleBufferRef)sampleBuffer frameNumber:(int)frameNumber frameType:(int)frameType;
- (instancetype)initWithMetalPlanes:(NSArray<id<MTLTexture>> *)planes
                              width:(size_t)width
                             height:(size_t)height
                         colorSpace:(int)colorSpace
                          fullRange:(BOOL)fullRange
                              isHdr:(BOOL)isHdr
                            is10Bit:(BOOL)is10Bit
                        frameNumber:(int)frameNumber
                          frameType:(int)frameType
                                pts:(CMTime)pts
                       releaseBlock:(nullable void (^)(void))releaseBlock;
- (void)dealloc;
- (CFTimeInterval)pts;
- (CFTimeInterval)duration;
- (void)setDurationFromNext:(Frame *)nextFrame;
- (BOOL)durationIsValid;
- (CFDictionaryRef)getFormatDescExtensions;
- (size_t)width;
- (size_t)height;

@end
