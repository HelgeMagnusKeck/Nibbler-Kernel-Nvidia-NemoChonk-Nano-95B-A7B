// tensors.cpp - the model's tensors by name for the test of the products (kt.h). A file of its own because CUDA code cannot
// include the reader of the checkpoint.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "model/model.h"
#include "tests/devdirs.h"

namespace kt {

std::vector<uint8_t> read_tensor(const std::string& name) {
    static const auto index = fp4::model::TensorIndex::open(fp4::model::dev_model_dir());
    const auto stop = [](const std::string& why) {
        std::printf("FAIL %s\n", why.c_str());
        std::exit(1);
    };
    if (!index) stop(index.error().message);
    const fp4::model::TensorInfo* t = index->find(name);
    if (!t) stop("the model has no tensor " + name);
    std::vector<uint8_t> v(t->bytes);
    std::ifstream in(index->files()[t->file], std::ios::binary);
    in.seekg(static_cast<std::streamoff>(t->offset));
    if (!in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size()))) stop("cannot read " + name);
    return v;
}

}  // namespace kt
