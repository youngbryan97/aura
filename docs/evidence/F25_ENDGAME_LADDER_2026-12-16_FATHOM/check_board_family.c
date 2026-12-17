/* Independent placement and Bellman check for pawnless placements on an 8x8 sub-board.
 * Usage: check_board_family SYZYGY_DIR WIDTH HEIGHT MATERIAL ARRAY [MATERIAL ARRAY ...]
 * Supply the complete capture closure, with letters ordered as in the value arrays.
 */
#include <inttypes.h>
#include <stdint.h>
#include "tbprobe.c"

typedef struct {
    const char *name;
    size_t count;
    uint64_t slots;
    int16_t *values;
    Pos material;
} Table;

static unsigned width, height, squares;
static uint64_t inside;
static Table *tables;
static size_t table_count;

static uint64_t *kind(Pos *pos, char piece) {
    switch (piece) {
        case 'K': return &pos->kings;
        case 'Q': return &pos->queens;
        case 'R': return &pos->rooks;
        case 'B': return &pos->bishops;
        case 'N': return &pos->knights;
        default:  return NULL;
    }
}

static bool place(Table *table, uint64_t address, Pos *pos) {
    *pos = (Pos){.turn = (address & 1u) == 0};
    uint64_t placement = address >> 1;
    for (size_t offset = table->count; offset > 0; --offset) {
        char piece = table->name[offset - 1];
        if (piece == 'v') {
            continue;
        }
        uint64_t *side = strchr(table->name + offset, 'v') ? &pos->white : &pos->black;
        unsigned cell = placement % squares;
        placement /= squares;
        uint64_t mask = UINT64_C(1) << ((cell / width) * 8 + (cell % width));
        uint64_t *of_kind = kind(pos, piece);
        if (!of_kind || mask & (pos->white | pos->black)) {
            return false;
        }
        uint64_t later = *of_kind & *side;
        if (offset < table->count && table->name[offset] == piece && mask >= (later & -later)) {
            return false;
        }
        *side |= mask;
        *of_kind |= mask;
    }
    return true;
}

static bool read_table(Table *table, const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        return false;
    }
    table->values = malloc(table->slots * sizeof(*table->values));
    size_t copied = table->values ? fread(table->values, sizeof(*table->values), table->slots, file) : 0;
    int extra = fgetc(file);
    bool okay = copied == table->slots && extra == EOF && !ferror(file);
    fclose(file);
    return okay;
}

static bool same_material(const Pos *left, const Pos *right) {
    const uint64_t a[] = {left->kings, left->queens, left->rooks, left->bishops, left->knights};
    const uint64_t b[] = {right->kings, right->queens, right->rooks, right->bishops, right->knights};
    for (unsigned i = 0; i < sizeof(a) / sizeof(a[0]); ++i) {
        if (popcount(a[i] & left->white) != popcount(b[i] & right->white)
                || popcount(a[i] & left->black) != popcount(b[i] & right->black)) {
            return false;
        }
    }
    return true;
}

static bool lookup(Pos *pos, int *value) {
    for (size_t i = 0; i < table_count; ++i) {
        Table *table = &tables[i];
        if (!same_material(pos, &table->material)) {
            continue;
        }
        uint64_t left = pos->white, available = 0, address = 0;
        char previous = '\0';
        for (const char *p = table->name; *p; ++p) {
            if (*p == 'v') {
                left = pos->black;
                previous = '\0';
                continue;
            }
            if (*p != previous) {
                available = *kind(pos, *p) & left;
                previous = *p;
            }
            unsigned square = lsb(available);
            available &= available - 1;
            address = address * squares + (square / 8) * width + (square % 8);
        }
        *value = table->values[address * 2 + !pos->turn];
        return true;
    }
    return false;
}

static bool recurrence(const Pos *pos, int value, uint64_t *edges, uint64_t *missing) {
    TbMove moves[TB_MAX_MOVES];
    TbMove *end = gen_moves(pos, moves);
    int actor = pos->turn ? 1 : -1;
    int best = -2, length = 0;
    for (TbMove *move = moves; move < end; ++move) {
        Pos next;
        if (!do_move(&next, pos, *move) || (next.white | next.black) & ~inside) {
            continue;
        }
        ++*edges;
        int child = 0;
        if (!lookup(&next, &child)) {
            ++*missing;
            continue;
        }
        child *= actor;
        int result = (child > 0) - (child < 0);
        int distance = abs(child);
        if (result > best || (result == best && ((result > 0 && distance < length)
                                                || (result < 0 && distance > length)))) {
            best = result;
            length = distance;
        }
    }
    if (best == -2) {
        return value == (is_check(pos) ? -actor : 0);
    }
    return value == actor * best * (length + 1);
}

int main(int argc, char **argv) {
    if (argc < 6 || argc % 2 || !tb_init(argv[1])) {
        return 2;
    }
    width = atoi(argv[2]);
    height = atoi(argv[3]);
    if (!width || width > 8 || !height || height > 8) {
        return 2;
    }
    squares = width * height;
    for (unsigned cell = 0; cell < squares; ++cell) {
        inside |= UINT64_C(1) << ((cell / width) * 8 + (cell % width));
    }
    table_count = (argc - 4) / 2;
    tables = calloc(table_count, sizeof(*tables));
    if (!tables) {
        return 2;
    }
    for (size_t i = 0; i < table_count; ++i) {
        Table *table = &tables[i];
        table->name = argv[4 + i * 2];
        table->count = strlen(table->name);
        table->slots = 2;
        uint64_t address = 0;
        for (const char *p = table->name; *p; ++p) {
            if (*p != 'v') {
                address = address * squares + (p - table->name);
                table->slots *= squares;
            }
        }
        if (table->slots > (UINT64_C(1) << 31) || !place(table, address * 2, &table->material)
                || !read_table(table, argv[5 + i * 2])) {
            return 3;
        }
    }
    bool failed = false;
    for (size_t i = 0; i < table_count; ++i) {
        Table *table = &tables[i];
        uint64_t legal = 0, edges = 0, wrong = 0, missing = 0;
        for (uint64_t address = 0; address < table->slots; ++address) {
            Pos pos;
            if (!place(table, address, &pos) || !is_valid(&pos)) {
                continue;
            }
            ++legal;
            if (!recurrence(&pos, table->values[address], &edges, &missing)) {
                if (wrong < 8) {
                    fprintf(stderr, "%s at %" PRIu64 " fails its distance recurrence\n", table->name, address);
                }
                ++wrong;
            }
        }
        printf("{\"material\": \"%s\", \"positions\": %" PRIu64 ", \"edges\": %" PRIu64
               ", \"wrong\": %" PRIu64 ", \"missing\": %" PRIu64 "}\n",
               table->name, legal, edges, wrong, missing);
        fflush(stdout);
        failed |= wrong || missing;
    }
    tb_free();
    for (size_t i = 0; i < table_count; ++i) {
        free(tables[i].values);
    }
    free(tables);
    return failed;
}
