#include "../common/checks.hpp"
#include "stream-triggering.h"

int main(int argc, char* argv[])
{
    Checks::init(&argc, &argv, 1);

    MPI_Info gpu_info = Common::make_gpu_mem_info();
    for (MPI_Info info : {MPI_INFO_NULL, gpu_info})
    {
        const char* kind = (MPI_INFO_NULL == info) ? "system" : "GPU";

        void* buf = nullptr;
        MPIS_Alloc_mem(sizeof(int) * 64, info, &buf);
        EXPECT(nullptr != buf, "%s allocation returned null", kind);
        EXPECT(MPIS_SUCCESS == MPIS_Free_mem(buf), "freeing %s memory failed", kind);
        EXPECT(Checks::throws([&] { MPIS_Free_mem(buf); }),
               "a double free of %s memory was accepted", kind);

        /* The same address may come back; it must be freeable again */
        MPIS_Alloc_mem(sizeof(int) * 64, info, &buf);
        EXPECT(MPIS_SUCCESS == MPIS_Free_mem(buf), "freeing reallocated %s memory failed",
               kind);
    }
    MPI_Info_free(&gpu_info);

    int not_ours = 0;
    EXPECT(Checks::throws([&] { MPIS_Free_mem(&not_ours); }),
           "freeing memory not from MPIS_Alloc_mem was accepted");
    EXPECT(MPIS_SUCCESS == MPIS_Free_mem(nullptr), "freeing a null pointer failed");

    return Checks::finish("free_mem");
}
