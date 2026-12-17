#include "helpers.hpp"
#include "stream-triggering.h"

extern "C" {

int MPIS_Free_mem(void* baseptr)
{
    MPIS_BINDING_ENTER

    /* Like free(), a null pointer is a no-op */
    if (nullptr == baseptr)
    {
        return MPIS_SUCCESS;
    }

    auto entry = deletors.find(baseptr);
    if (deletors.end() == entry)
    {
        throw std::runtime_error(
            "MPIS_Free_mem: memory not from MPIS_Alloc_mem, or already freed");
    }

    /* Forget the pointer before freeing it, so a failed free can't be repeated */
    std::function<void()> delete_fn = std::move(entry->second);
    deletors.erase(entry);
    delete_fn();

    MPIS_BINDING_EXIT
    return MPIS_SUCCESS;
}
}
