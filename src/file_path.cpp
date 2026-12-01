// SPDX-License-Identifier: Apache-2.0
#include "file_path.h"
#include <errno.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif
namespace magi2
{
#ifdef _WIN32
std::wstring native_path(const std::string& path)
{
    int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, 0, 0);
    if (size <= 0)
        return std::wstring();
    std::wstring result(size, L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, &result[0], size) != size)
        return std::wstring();
    result.resize(size - 1);
    return result;
}
#endif
std::string parent_path(const std::string& path)
{
#ifdef _WIN32
    size_t at = path.find_last_of("/\\");
    if (at == 2 && path[1] == ':')
        return path.substr(0, 3);
#else
    size_t at = path.rfind('/');
#endif
    return at == std::string::npos ? std::string() : path.substr(0, at == 0 ? 1 : at);
}
bool file_exists(const std::string& path, bool& error)
{
#ifdef _WIN32
    const std::wstring name = native_path(path);
    DWORD attr = GetFileAttributesW(name.c_str());
    DWORD status = attr == INVALID_FILE_ATTRIBUTES ? GetLastError() : ERROR_SUCCESS;
    error = status != ERROR_SUCCESS && status != ERROR_FILE_NOT_FOUND && status != ERROR_PATH_NOT_FOUND;
    return attr != INVALID_FILE_ATTRIBUTES;
#else
    struct stat st;
    bool exists = stat(path.c_str(), &st) == 0;
    error = !exists && errno != ENOENT && errno != ENOTDIR;
    return exists;
#endif
}
bool make_directory(const std::string& path)
{
#ifdef _WIN32
    return CreateDirectoryW(native_path(path).c_str(), 0) != 0;
#else
    return mkdir(path.c_str(), 0777) == 0;
#endif
}
bool make_directories(const std::string& path)
{
    if (path.empty())
        return true;
#ifdef _WIN32
    DWORD attr = GetFileAttributesW(native_path(path).c_str());
    if (attr != INVALID_FILE_ATTRIBUTES)
        return (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st;
    if (!stat(path.c_str(), &st))
        return S_ISDIR(st.st_mode);
#endif
    std::string parent = parent_path(path);
    if (parent == path || !make_directories(parent))
        return false;
    if (make_directory(path))
        return true;
#ifdef _WIN32
    attr = GetFileAttributesW(native_path(path).c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    return !stat(path.c_str(), &st) && S_ISDIR(st.st_mode);
#endif
}
bool move_file(const std::string& from, const std::string& to)
{
#ifdef _WIN32
    return MoveFileExW(native_path(from).c_str(), native_path(to).c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(from.c_str(), to.c_str()) == 0;
#endif
}
void remove_path(const std::string& path, bool directory)
{
#ifdef _WIN32
    if (directory)
        RemoveDirectoryW(native_path(path).c_str());
    else
        DeleteFileW(native_path(path).c_str());
#else
    if (directory)
        rmdir(path.c_str());
    else
        unlink(path.c_str());
#endif
}
}
