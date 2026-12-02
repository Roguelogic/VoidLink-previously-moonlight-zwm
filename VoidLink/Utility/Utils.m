//
//  Utils.m
//  Moonlight
//
//  Created by Diego Waxemberg on 10/20/14.
//  Copyright (c) 2014 Moonlight Stream. All rights reserved.
//

#import "Utils.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netdb.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>
#import <AVFoundation/AVFoundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import "LocalizationHelper.h"

@implementation Utils
NSString *const deviceName = @"roth";

+ (NSData*) randomBytes:(NSInteger)length {
    char* bytes = malloc(length);
    arc4random_buf(bytes, length);
    NSData* randomData = [NSData dataWithBytes:bytes length:length];
    free(bytes);
    return randomData;
}

+ (NSData*) hexToBytes:(NSString*) hex {
    unsigned long len = [hex length];
    NSMutableData* data = [NSMutableData dataWithCapacity:len / 2];
    char byteChars[3] = {'\0','\0','\0'};
    unsigned long wholeByte;
    
    const char *chars = [hex UTF8String];
    int i = 0;
    while (i < len) {
        byteChars[0] = chars[i++];
        byteChars[1] = chars[i++];
        wholeByte = strtoul(byteChars, NULL, 16);
        [data appendBytes:&wholeByte length:1];
    }
    
    return data;
}

+ (NSString*) bytesToHex:(NSData*)data {
    const unsigned char* bytes = [data bytes];
    NSMutableString *hex = [[NSMutableString alloc] init];
    for (int i = 0; i < [data length]; i++) {
        [hex appendFormat:@"%02X" , bytes[i]];
    }
    return hex;
}

+ (BOOL)isActiveNetworkVPN {
    NSDictionary *dict = CFBridgingRelease(CFNetworkCopySystemProxySettings());
    NSArray *keys = [dict[@"__SCOPED__"] allKeys];
    for (NSString *key in keys) {
        if ([key containsString:@"tap"] ||
            [key containsString:@"tun"] ||
            [key containsString:@"ppp"] ||
            [key containsString:@"ipsec"]) {
            return YES;
        }
    }
    return NO;
}

+ (BOOL)isInterfaceNameVPN:(const char *)ifName {
    if (ifName == NULL || ifName[0] == '\0') {
        return NO;
    }
    NSString *name = [NSString stringWithUTF8String:ifName];
    if (name.length == 0) {
        return NO;
    }
    return [name localizedCaseInsensitiveContainsString:@"tap"] ||
           [name localizedCaseInsensitiveContainsString:@"tun"] ||
           [name localizedCaseInsensitiveContainsString:@"ppp"] ||
           [name localizedCaseInsensitiveContainsString:@"ipsec"];
}

+ (BOOL)isAddressRoutedOverVPN:(NSString *)address {
    if (address.length == 0) {
        return [self isActiveNetworkVPN];
    }

    NSString *rawHost = [[self addressPortStringToAddress:address] trim];
    if (rawHost.length == 0) {
        return [self isActiveNetworkVPN];
    }

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;

    struct addrinfo *res = NULL;
    if (getaddrinfo(rawHost.UTF8String, "47998", &hints, &res) != 0 || res == NULL) {
        if (res != NULL) {
            freeaddrinfo(res);
        }
        return [self isActiveNetworkVPN];
    }

    struct sockaddr_storage localAddr;
    memset(&localAddr, 0, sizeof(localAddr));
    socklen_t localLen = sizeof(localAddr);
    BOOL haveLocalAddr = NO;

    for (struct addrinfo *rp = res; rp != NULL; rp = rp->ai_next) {
        int fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) {
            continue;
        }
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
            localLen = sizeof(localAddr);
            if (getsockname(fd, (struct sockaddr *)&localAddr, &localLen) == 0) {
                haveLocalAddr = YES;
            }
        }
        close(fd);
        if (haveLocalAddr) {
            break;
        }
    }
    freeaddrinfo(res);

    if (!haveLocalAddr) {
        return [self isActiveNetworkVPN];
    }

    struct ifaddrs *ifap = NULL;
    if (getifaddrs(&ifap) != 0 || ifap == NULL) {
        if (ifap != NULL) {
            freeifaddrs(ifap);
        }
        return [self isActiveNetworkVPN];
    }

    BOOL matchedVpn = NO;
    BOOL matchedNonVpn = NO;
    for (struct ifaddrs *ifa = ifap; ifa != NULL; ifa = ifa->ifa_next) {
        if (ifa->ifa_addr == NULL || ifa->ifa_name == NULL || (ifa->ifa_flags & IFF_UP) == 0) {
            continue;
        }
        if (ifa->ifa_addr->sa_family != localAddr.ss_family) {
            continue;
        }

        BOOL ipMatched = NO;
        if (localAddr.ss_family == AF_INET) {
            const struct sockaddr_in *a = (const struct sockaddr_in *)&localAddr;
            const struct sockaddr_in *b = (const struct sockaddr_in *)ifa->ifa_addr;
            ipMatched = (a->sin_addr.s_addr == b->sin_addr.s_addr);
        } else if (localAddr.ss_family == AF_INET6) {
            const struct sockaddr_in6 *a = (const struct sockaddr_in6 *)&localAddr;
            const struct sockaddr_in6 *b = (const struct sockaddr_in6 *)ifa->ifa_addr;
            if (memcmp(&a->sin6_addr, &b->sin6_addr, sizeof(a->sin6_addr)) == 0) {
                ipMatched = (a->sin6_scope_id == 0 || b->sin6_scope_id == 0 || a->sin6_scope_id == b->sin6_scope_id);
            } else if (IN6_IS_ADDR_LINKLOCAL(&a->sin6_addr) && IN6_IS_ADDR_LINKLOCAL(&b->sin6_addr)) {
                // Darwin embeds scope in bytes [2..3] of link-local sin6_addr
                if (memcmp(&a->sin6_addr.s6_addr[0], &b->sin6_addr.s6_addr[0], 2) == 0 &&
                    memcmp(&a->sin6_addr.s6_addr[4], &b->sin6_addr.s6_addr[4], 12) == 0) {
                    unsigned int ifIndex = if_nametoindex(ifa->ifa_name);
                    ipMatched = (a->sin6_scope_id == 0 || ifIndex == 0 || a->sin6_scope_id == ifIndex);
                }
            }
        }

        if (!ipMatched) {
            continue;
        }
        if ([self isInterfaceNameVPN:ifa->ifa_name]) {
            matchedVpn = YES;
        } else {
            matchedNonVpn = YES;
        }
    }
    freeifaddrs(ifap);

    if (matchedVpn) {
        return YES;
    }
    if (matchedNonVpn) {
        return NO;
    }
    return [self isActiveNetworkVPN];
}

#if !TARGET_OS_TV
+ (void) launchUrl:(NSString*)urlString {
    [[UIApplication sharedApplication] openURL:[NSURL URLWithString:urlString] options:@{} completionHandler:nil];
}
#endif

+ (void) addHelpOptionToDialog:(UIAlertController*)dialog {
    return;/*
#if !TARGET_OS_TV
    // tvOS doesn't have a browser
    [dialog addAction:[UIAlertAction actionWithTitle:[LocalizationHelper localizedStringForKey:@"Help"] style:UIAlertActionStyleDefault handler:^(UIAlertAction* action){
        [Utils launchUrl:@"https://github.com/moonlight-stream/moonlight-docs/wiki/Troubleshooting"];
    }]];
#endif
 */
}

+ (BOOL) parseAddressPortString:(NSString*)addressPort address:(NSRange*)address port:(NSRange*)port {
    if (![addressPort containsString:@":"]) {
        // If there's no port or IPv6 separator, the whole thing is an address
        *address = NSMakeRange(0, [addressPort length]);
        *port = NSMakeRange(NSNotFound, 0);
        return TRUE;
    }
    
    NSInteger locationOfOpeningBracket = [addressPort rangeOfString:@"["].location;
    NSInteger locationOfClosingBracket = [addressPort rangeOfString:@"]"].location;
    if (locationOfOpeningBracket != NSNotFound || locationOfClosingBracket != NSNotFound) {
        // If we have brackets, it's an IPv6 address
        if (locationOfOpeningBracket == NSNotFound || locationOfClosingBracket == NSNotFound ||
            locationOfClosingBracket < locationOfOpeningBracket) {
            // Invalid address format
            return FALSE;
        }
        
        // Cut at the brackets
        *address = NSMakeRange(locationOfOpeningBracket + 1, locationOfClosingBracket - locationOfOpeningBracket - 1);
    }
    else {
        // A bare IPv6 literal uses the default port. A custom port needs brackets.
        NSRange scope = [addressPort rangeOfString:@"%"];
        NSString *literal = scope.location == NSNotFound ? addressPort : [addressPort substringToIndex:scope.location];
        struct in6_addr ipv6;
        if (inet_pton(AF_INET6, literal.UTF8String, &ipv6) == 1) {
            *address = NSMakeRange(0, addressPort.length);
            *port = NSMakeRange(NSNotFound, 0);
            return TRUE;
        }
        *address = NSMakeRange(0, [addressPort rangeOfString:@":"].location);
    }
    
    NSUInteger remainingStringLocation = address->location + address->length;
    NSRange remainingStringRange = NSMakeRange(remainingStringLocation, [addressPort length] - remainingStringLocation);
    NSInteger locationOfPortSeparator = [addressPort rangeOfString:@":" options:0 range:remainingStringRange].location;
    if (locationOfPortSeparator != NSNotFound) {
        *port = NSMakeRange(locationOfPortSeparator + 1, [addressPort length] - locationOfPortSeparator - 1);
    }
    else {
        *port = NSMakeRange(NSNotFound, 0);
    }
    
    return TRUE;
}

+ (NSString*) addressPortStringToAddress:(NSString*)addressPort {
    NSRange addressRange, portRange;
    if (![self parseAddressPortString:addressPort address:&addressRange port:&portRange]) {
        return nil;
    }
    
    return [addressPort substringWithRange:addressRange];
}

+ (unsigned short) addressPortStringToPort:(NSString*)addressPort {
    NSRange addressRange, portRange;
    if (![self parseAddressPortString:addressPort address:&addressRange port:&portRange] || portRange.location == NSNotFound) {
        return 47989;
    }
    
    return [[addressPort substringWithRange:portRange] integerValue];
}

+ (NSString*) addressAndPortToAddressPortString:(NSString*)address port:(unsigned short)port {
    if ([address containsString:@":"]) {
        // IPv6 addresses require escaping
        return [NSString stringWithFormat:@"[%@]:%u", address, port];
    }
    else {
        return [NSString stringWithFormat:@"%@:%u", address, port];
    }
}

+ (bool)hdrSupported{
    return VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC) && (AVPlayer.availableHDRModes & AVPlayerHDRModeHDR10);
}

@end

@implementation NSString (NSStringWithTrim)

- (NSString *)trim {
    return [self stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
}

@end
