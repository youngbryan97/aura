#include <inttypes.h>
#include <stdint.h>
#include "tbprobe.c"

enum { ROOK_ENDING, QUEEN_ENDING, BOTH_ENDING, ENDING_COUNT };
static int16_t *tables[ENDING_COUNT];
static const uint32_t counts[] = {2u << 18, 2u << 18, 2u << 24};

static int16_t *read_table(const char *path, uint32_t count) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        return NULL;
    }
    int16_t *result = malloc(count * sizeof(*result));
    size_t n = result ? fread(result, sizeof(*result), count, file) : 0;
    int extra = fgetc(file);
    int failed = ferror(file);
    fclose(file);
    if (n != count || extra != EOF || failed) {
        free(result);
        return NULL;
    }
    return result;
}

static Pos unpack(uint32_t index, unsigned ending) {
    uint32_t placement = index >> 1;
    uint64_t rook = 0, queen = 0;
    if (ending != QUEEN_ENDING) {
        rook = UINT64_C(1) << (placement & 63);
        placement >>= 6;
    }
    uint64_t bk = UINT64_C(1) << (placement & 63);
    placement >>= 6;
    if (ending != ROOK_ENDING) {
        queen = UINT64_C(1) << (placement & 63);
        placement >>= 6;
    }
    uint64_t wk = UINT64_C(1) << placement;
    return (Pos){.white = wk | queen, .black = bk | rook, .kings = wk | bk,
                 .queens = queen, .rooks = rook, .turn = (index & 1u) == 0};
}

static int expected_child_value(const Pos *position) {
    unsigned placement = lsb(position->kings & position->white);
    if (position->queens) {
        placement = placement * 64 + lsb(position->queens);
    }
    placement = placement * 64 + lsb(position->kings & position->black);
    if (position->rooks) {
        placement = placement * 64 + lsb(position->rooks);
    }
    unsigned index = placement * 2 + !position->turn;
    if (position->queens && position->rooks) {
        return tables[BOTH_ENDING][index];
    }
    if (position->queens) {
        return tables[QUEEN_ENDING][index];
    }
    if (position->rooks) {
        return tables[ROOK_ENDING][index];
    }
    return 0;
}

static int compare(const Pos *position, int value, uint64_t *edges) {
    TbMove moves[TB_MAX_MOVES];
    TbMove *end = gen_moves(position, moves);
    int actor = position->turn ? 1 : -1;
    int best_outcome = -2, best_distance = 0;
    for (TbMove *move = moves; move != end; ++move) {
        Pos next;
        if (!do_move(&next, position, *move)) {
            continue;
        }
        ++(*edges);
        int child = actor * expected_child_value(&next);
        int outcome = (child > 0) - (child < 0);
        int distance = abs(child);
        if (outcome > best_outcome
            || (outcome == best_outcome && ((outcome > 0 && distance < best_distance)
                                          || (outcome < 0 && distance > best_distance)))) {
            best_outcome = outcome;
            best_distance = distance;
        }
    }
    if (best_outcome == -2) {
        return value == (is_check(position) ? -actor : 0);
    }
    return value == actor * best_outcome * (best_distance + 1);
}

int main(int argc, char **argv) {
    if (argc != 5 || !tb_init(argv[1])) {
        return 2;
    }
    for (unsigned ending = 0; ending < ENDING_COUNT; ++ending) {
        tables[ending] = read_table(argv[2 + ending], counts[ending]);
        if (!tables[ending]) {
            return 3;
        }
    }
    int failed = 0;
    for (unsigned ending = 0; ending < ENDING_COUNT; ++ending) {
        uint64_t legal = 0, edges = 0, wrong = 0;
        for (uint32_t index = 0; index < counts[ending]; ++index) {
            Pos position = unpack(index, ending);
            if (!is_valid(&position)) {
                continue;
            }
            ++legal;
            if (!compare(&position, tables[ending][index], &edges)) {
                if (wrong < 8) {
                    fprintf(stderr, "class %u slot %" PRIu32 " fails its distance recurrence\n", ending, index);
                }
                ++wrong;
            }
        }
        printf("{\"class\": %u, \"positions\": %" PRIu64 ", \"edges\": %" PRIu64 ", \"wrong\": %" PRIu64 "}\n",
               ending, legal, edges, wrong);
        fflush(stdout);
        failed |= wrong != 0;
    }
    tb_free();
    for (unsigned i = 0; i < ENDING_COUNT; ++i) {
        free(tables[i]);
    }
    return failed;
}
