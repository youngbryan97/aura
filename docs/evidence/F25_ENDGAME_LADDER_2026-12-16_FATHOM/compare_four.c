#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "tbprobe.c"

int main(int argc, char **argv) {
    if ((argc != 3 && argc != 4) || !tb_init(argv[1]) || TB_LARGEST < 4) {
        return 2;
    }
    const bool bishop_knight = argc == 4 && strcmp(argv[3], "KBNvK") == 0;
    if (argc == 4 && !bishop_knight) {
        return 2;
    }
    FILE *file = fopen(argv[2], "rb");
    if (!file) {
        return 2;
    }
    uint64_t legal = 0, compared = 0, missing = 0, wrong = 0, cursed = 0;
    const uint32_t capacity = UINT32_C(2) << 24;
    for (uint32_t index = 0; index < capacity; ++index) {
        unsigned char bytes[2];
        if (fread(bytes, sizeof bytes, 1, file) != 1) {
            return 3;
        }
        int16_t actual = (int16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8));
        uint32_t placement = index >> 1;
        uint64_t first = UINT64_C(1) << (placement >> 18);
        uint64_t second = UINT64_C(1) << ((placement >> 12) & 63);
        uint64_t third = UINT64_C(1) << ((placement >> 6) & 63);
        uint64_t fourth = UINT64_C(1) << (placement & 63);
        Pos position = bishop_knight
            ? (Pos){.white = first | second | third, .black = fourth,
                    .kings = second | fourth, .bishops = first, .knights = third, .turn = (index & 1) == 0}
            : (Pos){.white = first | second, .black = third | fourth,
                    .kings = first | third, .queens = second, .rooks = fourth, .turn = (index & 1) == 0};
        if (!is_valid(&position)) {
            continue;
        }
        ++legal;
        unsigned wdl = tb_probe_wdl(
            position.white, position.black, position.kings, position.queens,
            position.rooks, position.bishops, position.knights, 0, 0, 0, 0, position.turn
        );
        if (wdl == TB_RESULT_FAILED) {
            ++missing;
            continue;
        }
        ++compared;
        cursed += wdl == TB_CURSED_WIN || wdl == TB_BLESSED_LOSS;
        int sign = (wdl > TB_DRAW) - (wdl < TB_DRAW);
        if (!position.turn) {
            sign = -sign;
        }
        if (sign != (actual > 0) - (actual < 0)) {
            if (wrong < 8) {
                fprintf(stderr, "slot %" PRIu32 " has value %d and expected sign %d\n", index, actual, sign);
            }
            ++wrong;
        }
    }
    if (fgetc(file) != EOF || ferror(file)) {
        return 3;
    }
    fclose(file);
    tb_free();
    printf("{\"slots\": %" PRIu32 ", \"legal\": %" PRIu64 ", \"compared\": %" PRIu64
           ", \"missing\": %" PRIu64 ", \"wrong\": %" PRIu64 ", \"cursed\": %" PRIu64 "}\n",
           capacity, legal, compared, missing, wrong, cursed);
    return wrong || missing;
}
