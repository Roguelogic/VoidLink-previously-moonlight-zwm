#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

@interface PyroWaveDecoder : NSObject

+ (BOOL)isSupported;

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(int)width
                                 height:(int)height
                              chroma444:(BOOL)chroma444
                                is10Bit:(BOOL)is10Bit;

- (nullable NSArray<id<MTLTexture>> *)decodeFrameData:(const uint8_t *)data
                                               length:(size_t)length
                                           readyEvent:(id<MTLSharedEvent> _Nullable * _Nonnull)outReadyEvent
                                           readyValue:(uint64_t * _Nonnull)outReadyValue
                                    completionHandler:(nullable void (^)(BOOL ok))completionHandler
                                         releaseBlock:(void (^ _Nullable * _Nonnull)(void))outReleaseBlock;

- (void)invalidate;

@end

NS_ASSUME_NONNULL_END
