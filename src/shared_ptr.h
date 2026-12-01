// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace magi2
{
// Shares simulated allocations between views while planning a VAE graph.
template <class T> class SharedPtr
{
public:
    explicit SharedPtr(T* p = 0)
        : ptr(p)
        , refs(p ? new unsigned(1) : 0)
    {
    }
    SharedPtr(const SharedPtr& other)
        : ptr(other.ptr)
        , refs(other.refs)
    {
        if (refs)
            ++*refs;
    }
    SharedPtr& operator=(const SharedPtr& other)
    {
        if (other.refs)
            ++*other.refs;
        clear();
        ptr = other.ptr;
        refs = other.refs;
        return *this;
    }
    ~SharedPtr()
    {
        clear();
    }
    T* operator->() const
    {
        return ptr;
    }
    operator bool() const
    {
        return ptr != 0;
    }
    unsigned use_count() const
    {
        return refs ? *refs : 0;
    }
    void reset()
    {
        clear();
        ptr = 0;
        refs = 0;
    }

private:
    void clear()
    {
        if (refs && --*refs == 0)
        {
            delete ptr;
            delete refs;
        }
    }
    T* ptr;
    unsigned* refs;
};
}
