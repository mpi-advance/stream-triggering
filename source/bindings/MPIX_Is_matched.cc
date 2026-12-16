#include "helpers.hpp"

extern "C" {

int MPIS_Is_matched(MPIS_Request* request, int* matched)
{
    MPIS_BINDING_ENTER

    using namespace Communication;
    /* Neither a null request nor a match request is itself matched */
    (*matched) = !is_null_request(request) && !(*request)->match_handle &&
                 (*convert_request_ptr(request))->is_matched();

    MPIS_BINDING_EXIT
    return MPIS_SUCCESS;
}
}