// version.h - this kernel's version: in the server's status, and in the names of saved conversations.
#pragma once

#include <string_view>

namespace nano5 {

inline constexpr std::string_view kVersion = "1.0.0";
#ifdef NANO5_COMMIT
inline constexpr std::string_view kCommit = NANO5_COMMIT;   // CMakeLists.txt asks git
#else
inline constexpr std::string_view kCommit = "";
#endif

}  // namespace nano5
