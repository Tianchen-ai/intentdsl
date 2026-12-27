/* SPDX-License-Identifier: Apache-2.0
 * Adapted from Weft, Copyright 2026 Weft contributors.
 * Target/Emission/{FieldStorage,RVVBitplanes,RVVContraction,RVVPartial}.cpp.
 * The packed fields are byte-addressed, including unaligned records. */
#include <stdint.h>
#include <string.h>

static inline uint64_t intent_tile_fields(const uint8_t *w, int minimum) {
    uint32_t low, extra;
    memcpy(&low, w + 4 + 4 * minimum, sizeof(low));
    memcpy(&extra, w + 12, sizeof(extra));
    uint32_t high = ((low >> 2) & 0x30303030u) | ((extra >> (4 * minimum)) & 0x0f0f0f0fu);
    return (low & 0x3f3f3f3fu) | ((uint64_t)high << 32);
}
