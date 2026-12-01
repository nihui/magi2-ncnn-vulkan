// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <string>
namespace magi2
{
#ifdef _WIN32
std::wstring native_path(const std::string& path);
#else
inline const std::string& native_path(const std::string& path)
{
    return path;
}
#endif
std::string parent_path(const std::string& path);
bool file_exists(const std::string& path, bool& error);
bool make_directory(const std::string& path);
bool make_directories(const std::string& path);
bool move_file(const std::string& from, const std::string& to);
void remove_path(const std::string& path, bool directory);
}
