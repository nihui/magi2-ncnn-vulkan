// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace magi2
{
template <class T> class ScopedPtr
{
public:
    explicit ScopedPtr(T* p = 0)
        : ptr(p)
    {
    }
    ~ScopedPtr()
    {
        delete ptr;
    }
    void reset(T* p = 0)
    {
        if (ptr != p)
        {
            delete ptr;
            ptr = p;
        }
    }
    T* get() const
    {
        return ptr;
    }
    T* release()
    {
        T* p = ptr;
        ptr = 0;
        return p;
    }
    T* operator->() const
    {
        return ptr;
    }
    T& operator*() const
    {
        return *ptr;
    }
    operator bool() const
    {
        return ptr != 0;
    }

private:
    ScopedPtr(const ScopedPtr&);
    ScopedPtr& operator=(const ScopedPtr&);
    T* ptr;
};
}
