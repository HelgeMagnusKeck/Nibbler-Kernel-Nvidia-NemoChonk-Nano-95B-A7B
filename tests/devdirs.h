// devdirs.h - where the tests and the command-line runner find the model's files: NANO5_MODEL_DIR names the folder of
// the model, NANO5_TRUNK4_FILE the side file with calibrated 4-bit values, NANO5_GOLDEN a folder that
// tests/reference/golden.py has written. The kernel never reads them: a server names its files with options. Standard
// library only, so CUDA test files can include it too.
#pragma once

#include <cstdlib>
#include <string>

namespace fp4::model {

// The variable's value; its name when it is not set, so that an error says what is missing.
inline std::string dev_path(const char* variable) {
    const char* value = std::getenv(variable);
    return value != nullptr && *value != '\0' ? value : std::string(variable) + "-is-not-set";
}
inline std::string dev_model_dir() { return dev_path("NANO5_MODEL_DIR"); }
inline std::string dev_trunk4_file() { return dev_path("NANO5_TRUNK4_FILE"); }
inline std::string dev_golden_dir() { return dev_path("NANO5_GOLDEN"); }

}  // namespace fp4::model
