// Potluck fork, change 24 ([TAG_RECURRENT_REPLAY]): the recurrent rollback window (n_rs_seq) is sized from every
// configured drafter, n-gram drafters included, capped at LLAMA_SPEC_RS_SEQ_MAX; the server cuts drafts to the window
// of a context of type RS; ngram-mod honours the cut (and counts only the tokens it returns as drafted).
// No model needed.

#include "common.h"
#include "speculative.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_failed = 0;

#define CHECK_EQ(a, b) do {                                                                                \
        const long long va = (long long) (a), vb = (long long) (b);                                       \
        if (va != vb) {                                                                                   \
            fprintf(stderr, "FAIL %s:%d: %s = %lld, expected %s = %lld\n", __FILE__, __LINE__, #a, va, #b, vb); \
            g_failed++;                                                                                   \
        }                                                                                                 \
    } while (0)

static common_params_speculative spec_of(std::vector<common_speculative_type> types) {
    common_params_speculative p;
    p.types = std::move(types);
    return p;
}

static void test_window() {
    // no speculative decoding: no window
    CHECK_EQ(spec_of({ COMMON_SPECULATIVE_TYPE_NONE }).need_n_rs_seq(), 0);
    CHECK_EQ(spec_of({}).need_n_rs_seq(), 0);

    // MTP alone: the window is its draft length, as before
    {
        auto p = spec_of({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
        p.draft.n_max = 1;
        CHECK_EQ(p.need_n_rs_seq(), 1);
        p.draft.n_max = 3;
        CHECK_EQ(p.need_n_rs_seq(), 3);
    }

    // ngram-mod alone: was 0 (every multi-token draft took a full checkpoint), now its n_max
    {
        auto p = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MOD });
        p.ngram_mod.n_max = 8;
        CHECK_EQ(p.need_n_rs_seq(), 8);
        p.ngram_mod.n_max = 16;
        CHECK_EQ(p.need_n_rs_seq(), 16);
        p.ngram_mod.n_max = LLAMA_SPEC_RS_SEQ_MAX;
        CHECK_EQ(p.need_n_rs_seq(), LLAMA_SPEC_RS_SEQ_MAX);
        // the default n_max (64) is capped
        p.ngram_mod = {};
        CHECK_EQ(p.ngram_mod.n_max, 64);
        CHECK_EQ(p.need_n_rs_seq(), LLAMA_SPEC_RS_SEQ_MAX);
    }

    // ngram-mod stacked on MTP n1: the window is the longest of the two (was 1); MTP's own draft length is untouched
    {
        auto p = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
        p.draft.n_max     = 1;
        p.ngram_mod.n_max = 16;
        CHECK_EQ(p.need_n_rs_seq(), 16);
        CHECK_EQ(p.draft.n_max, 1);
        p.ngram_mod.n_max = 1;
        p.draft.n_max     = 4;
        CHECK_EQ(p.need_n_rs_seq(), 4);
    }

    // the other n-gram drafters and the draft model count too
    {
        auto p = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE });
        p.ngram_simple.size_m = 12;
        CHECK_EQ(p.need_n_rs_seq(), 12);
        CHECK_EQ(spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_CACHE }).need_n_rs_seq(), 8);
        auto q = spec_of({ COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE });
        q.draft.n_max = 6;
        CHECK_EQ(q.need_n_rs_seq(), 6);
        q.draft.n_max = 100;
        CHECK_EQ(q.need_n_rs_seq(), LLAMA_SPEC_RS_SEQ_MAX);
    }
}

static void test_cap() {
    // RS: cut to the window
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 8, 100), 8);
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 8, 5), 5);
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 1, 64), 1);
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 16, 0), 0);
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 16, -1), -1);
    // the other types keep their draft length (checkpoints or a free partial removal)
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_FULL, 8, 100), 100);
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_PART, 0, 100), 100);
    CHECK_EQ(common_context_cap_draft(COMMON_CONTEXT_SEQ_RM_TYPE_NO, 0, 100), 100);
}

// ngram-mod on a repeating prompt: the draft is the continuation of the pattern, cut to the caller's n_max
static void test_ngram_mod_cut() {
    const int period = 10;
    llama_tokens prompt;
    for (int r = 0; r < 12; r++) {
        for (int i = 0; i < period; i++) {
            prompt.push_back(100 + i);
        }
    }
    const llama_token id_last = 100; // the pattern starts again

    struct tc { int n_max; int n_min; int dp_n_max; int expect; };
    const tc cases[] = {
        { 16, 2, -1, 16 }, // no cut: the drafter's own n_max
        { 16, 2,  4,  4 }, // cut to the window
        { 16, 2,  1,  1 }, // window below n_min: still needs n_min matching tokens, then cut
        { 16, 8,  4,  4 },
        {  3, 2,  8,  3 }, // window above the drafter's n_max
    };

    for (const auto & c : cases) {
        auto p = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MOD });
        p.ngram_mod.n_match = 4;
        p.ngram_mod.n_max   = c.n_max;
        p.ngram_mod.n_min   = c.n_min;

        common_speculative_ptr spec(common_speculative_init(p, 1));
        if (!spec) {
            fprintf(stderr, "FAIL: common_speculative_init returned null\n");
            g_failed++;
            return;
        }
        common_speculative_begin(spec.get(), 0, prompt);

        llama_tokens result;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = c.dp_n_max;
        dp.pos0     = (llama_pos) prompt.size();
        dp.id_last  = id_last;
        dp.prompt   = &prompt;
        dp.result   = &result;
        common_speculative_draft(spec.get());

        CHECK_EQ(result.size(), c.expect);
        for (size_t i = 0; i < result.size(); i++) {
            CHECK_EQ(result[i], 100 + (int) ((i + 1) % period));
        }
    }
}

int main() {
    test_window();
    test_cap();
    test_ngram_mod_cut();

    if (g_failed) {
        fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    printf("ok test-spec-rs-window\n");
    return 0;
}
