#include <cassert>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

struct OrtStatus {};
struct OrtSessionOptions {
    std::map<std::string, std::string> entries{
        {"session.disable_prepacking", "1"}, {"session.load_model_format", "ORT"},
        {"session.use_ort_model_bytes_directly", "1"}, {"session.use_env_allocators", "1"}};
    int width = 0;
};

struct OrtApi {
    enum Fault { clean, has, clone, alias, empty, missing, add, readback, wrong, truncated, leak };
    Fault fault = clean;
    mutable int clones = 0, released = 0, errors = 0;
    mutable OrtStatus failure;
    mutable OrtSessionOptions *original = nullptr;

    OrtStatus *HasSessionConfigEntry(const OrtSessionOptions *input, const char *key, int *out) const {
        if (fault == has) return &failure;
        *out = input->entries.count(key);
        return nullptr;
    }

    OrtStatus *CloneSessionOptions(const OrtSessionOptions *input, OrtSessionOptions **out) const {
        if (fault == clone) return &failure;
        if (fault == empty) return nullptr;
        if (fault == alias) {
            *out = original;
            return nullptr;
        }
        *out = new OrtSessionOptions(*input);
        ++clones;
        if (fault == missing) (*out)->entries.erase("session.disable_prepacking");
        return nullptr;
    }

    OrtStatus *AddSessionConfigEntry(OrtSessionOptions *options, const char *key, const char *value) const {
        assert(options != original && std::strcmp(key, "session.force_spinning_stop") == 0);
        assert(std::strcmp(value, "1") == 0);
        if (fault == add) return &failure;
        options->entries[key] = fault == wrong ? "0" : value;
        if (fault == leak) original->entries[key] = value;
        return nullptr;
    }

    OrtStatus *GetSessionConfigEntry(const OrtSessionOptions *input, const char *key, char *out, size_t *n) const {
        auto it = input->entries.find(key);
        if (it == input->entries.end() || (fault == readback && std::strcmp(key, "session.force_spinning_stop") == 0))
            return &failure;
        assert(*n > it->second.size());
        *n = it->second.size() + 1;
        std::memcpy(out, it->second.c_str(), *n);
        if (fault == truncated && std::strcmp(key, "session.force_spinning_stop") == 0) --*n;
        return nullptr;
    }

    void ReleaseStatus(OrtStatus *s) const {
        assert(s == &failure);
        ++errors;
    }

    void ReleaseSessionOptions(OrtSessionOptions *options) const {
        assert(options != original);
        delete options;
        ++released;
    }
};

#include "frontend.hpp"

int main() {
    for (const auto fault : {OrtApi::clean, OrtApi::has, OrtApi::clone, OrtApi::alias, OrtApi::empty,
                             OrtApi::missing, OrtApi::add, OrtApi::readback, OrtApi::wrong,
                             OrtApi::truncated, OrtApi::leak}) {
        OrtSessionOptions original;
        original.width = 7;
        OrtApi api;
        api.original = &original;
        api.fault = fault;
        int calls = 0;
        auto create = [&](OrtSessionOptions *opts) {
            ++calls;
            assert(opts != &original && opts->width == 7);
            auto expected = original.entries;
            expected["session.force_spinning_stop"] = "1";
            assert(opts->entries == expected && original.entries.size() == 4);
            return 0;
        };
        const int status = d52::session(&api, &original, "park", create);
        assert((status == 0) == (fault == OrtApi::clean));
        assert(calls == (fault == OrtApi::clean));
        assert(api.clones == api.released);
        assert(api.errors == (fault == OrtApi::has || fault == OrtApi::clone || fault == OrtApi::missing ||
                              fault == OrtApi::add || fault == OrtApi::readback));
        assert(d52_take() == (fault == OrtApi::clean ? 2 : -1));
        assert(d52_take() == 0);
    }

    OrtSessionOptions original;
    OrtApi api;
    api.original = &original;
    auto use = [&](OrtSessionOptions *value) {
        assert(value == &original && value->entries.size() == 4);
        return 0;
    };
    assert(d52::session(&api, &original, "stock", use) == 0);
    assert(d52_take() == 1 && api.clones == 0);
    for (const char *invalid : {static_cast<const char *>(nullptr), "", "Park", "stock "}) {
        assert(d52::session(&api, &original, invalid, use) != 0 && d52_take() == -1);
    }
    auto fail = [](OrtSessionOptions *) { return 17; };
    assert(d52::session(&api, &original, "park", fail) != 0 && d52_take() == -1);
    assert(api.released == 1 && original.entries.size() == 4);
    auto changed = [](OrtSessionOptions *value) {
        value->entries["session.force_spinning_stop"] = "0";
        return 0;
    };
    assert(d52::session(&api, &original, "park", changed) != 0 && d52_take() == -1);
    assert(api.released == 2 && original.entries.size() == 4);
    assert(d52::session(&api, &original, "stock", use) == 0);
    assert(d52::session(&api, &original, "stock", use) != 0 && d52_take() == -1);
    for (const auto *key : {"session.force_spinning_stop", "session.intra_op.allow_spinning"}) {
        original.entries[key] = "0";
        assert(d52::session(&api, &original, "park", use) != 0 && d52_take() == -1);
        original.entries.erase(key);
    }
}
