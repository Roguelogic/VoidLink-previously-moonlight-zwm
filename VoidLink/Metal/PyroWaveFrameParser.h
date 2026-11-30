#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pyrowave_client {
  constexpr uint32_t PADDING_MAGIC = 0xFFFFFFFFu;
  constexpr size_t PADDING_RECORD_MIN_BYTES = 8;

  inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  }

  inline bool validate_sequence_header(
    const uint8_t *hdr,
    int expected_width,
    int expected_height,
    bool expected_chroma444,
    uint32_t &out_seq
  ) {
    const uint32_t w0 = read_u32_le(hdr);
    const uint32_t w1 = read_u32_le(hdr + 4);
    if (w0 == PADDING_MAGIC || (w0 >> 31) == 0) {
      return false;
    }
    const uint32_t code = (w1 >> 24) & 0x3u;
    if (code != 0) {
      return false;
    }
    const int width = static_cast<int>((w0 & 0x3fffu) + 1);
    const int height = static_cast<int>(((w0 >> 14) & 0x3fffu) + 1);
    const bool chroma444 = ((w1 >> 26) & 0x1u) != 0;
    if (width != expected_width || height != expected_height || chroma444 != expected_chroma444) {
      return false;
    }
    out_seq = (w0 >> 28) & 0x7u;
    return true;
  }

  // Parses either record-framed PyroWave frames (aligned with 0xFFFFFFFF padding records)
  // or length-prefixed frames ([u32 LE packet_count]{[u32 LE packet_size][packet_bytes]}),
  // validating sequence header geometry, sequence numbers, and record bounds before emitting.
  template <typename EmitFn>
  bool parse_frame(
    const uint8_t *data,
    size_t size,
    int expected_width,
    int expected_height,
    bool expected_chroma444,
    EmitFn &&emit
  ) {
    if (!data || size < 4 || expected_width <= 0 || expected_height <= 0) {
      return false;
    }

    uint32_t expected_seq = 0;
    const uint32_t first_word = read_u32_le(data);

    // Record framing starts directly with the extended BitstreamSequenceHeader (MSB = 1).
    if ((first_word >> 31) != 0) {
      if (size < 8 || !validate_sequence_header(data, expected_width, expected_height, expected_chroma444, expected_seq)) {
        return false;
      }
      if (!emit(data, 8)) {
        return false;
      }

      size_t offset = 8;
      while (offset < size) {
        if (size - offset < 8) {
          return false;
        }
        const uint32_t w0 = read_u32_le(data + offset);
        const uint32_t w1 = read_u32_le(data + offset + 4);
        if (w0 == PADDING_MAGIC) {
          const uint64_t pad_bytes = uint64_t(PADDING_RECORD_MIN_BYTES) + uint64_t(w1) * 4ull;
          if (pad_bytes > size - offset) {
            return false;
          }
          offset += static_cast<size_t>(pad_bytes);
          continue;
        }

        if ((w0 >> 31) != 0) {
          return false;
        }
        if (((w0 >> 28) & 0x7u) != expected_seq) {
          return false;
        }
        const uint32_t payload_words = (w0 >> 16) & 0xfffu;
        if (payload_words < 2) {
          return false;
        }
        const size_t rec_bytes = static_cast<size_t>(payload_words) * 4;
        if (rec_bytes > size - offset) {
          return false;
        }
        if (!emit(data + offset, rec_bytes)) {
          return false;
        }
        offset += rec_bytes;
      }
      return true;
    }

    // Compatibility fallback: [u32 LE packet_count] { [u32 LE pkt_size] [pkt_bytes] }.
    const uint32_t packet_count = first_word;
    if (packet_count == 0) {
      return false;
    }
    size_t offset = 4;
    for (uint32_t i = 0; i < packet_count; i++) {
      if (size - offset < 4) {
        return false;
      }
      const uint32_t pkt_size = read_u32_le(data + offset);
      offset += 4;
      if (pkt_size == 0 || pkt_size > size - offset) {
        return false;
      }
      if (i == 0 && (pkt_size < 8 || !validate_sequence_header(data + offset, expected_width, expected_height, expected_chroma444, expected_seq))) {
        return false;
      }
      if (!emit(data + offset, pkt_size)) {
        return false;
      }
      offset += pkt_size;
    }
    return offset == size;
  }
}  // namespace pyrowave_client
