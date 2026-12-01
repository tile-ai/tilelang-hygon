/*!
 * \file hcu/utils/load_warp_partition.h
 * \brief Shared warp-packing arithmetic, independent of load atom selection.
 */
#ifndef TVM_TL_HCU_UTILS_LOAD_WARP_PARTITION_H_
#define TVM_TL_HCU_UTILS_LOAD_WARP_PARTITION_H_

#include <algorithm>

namespace tvm {
namespace tl {
namespace hcu {

enum class LoadWarpRepeatPolicy { kDisallow, kAllow };

// Pack the storage-major axis first. Extra warps may repeat on the other axis
// only when the caller's atom policy permits it. Every non-repeated wave must
// receive an integral number of atoms, so no remainder is left unloaded.
inline bool TryComputeLoadWarpPartition(bool trans, int block_mn, int block_k,
                                        int num_warps, int tile_mn, int tile_k,
                                        LoadWarpRepeatPolicy repeat_policy,
                                        int &warp_mn, int &warp_k) {
  if (num_warps < 1 || tile_mn < 1 || tile_k < 1 || block_k % tile_k != 0 ||
      block_mn % tile_mn != 0)
    return false;
  const int slots_mn = block_mn / tile_mn;
  const int slots_k = block_k / tile_k;
  const int slots_major = trans ? slots_k : slots_mn;
  const int max_major = std::min(slots_major, num_warps);
  for (int w_major = max_major; w_major >= 1; --w_major) {
    if (num_warps % w_major != 0)
      continue;
    const int w_minor = num_warps / w_major;
    const int wm = trans ? w_minor : w_major;
    const int wk = trans ? w_major : w_minor;
    if (repeat_policy == LoadWarpRepeatPolicy::kDisallow) {
      if (wm * tile_mn > block_mn || block_mn % (wm * tile_mn) != 0)
        continue;
      if (wk * tile_k > block_k || block_k % (wk * tile_k) != 0)
        continue;
    } else {
      if ((wm <= slots_mn && slots_mn % wm != 0) ||
          (wk <= slots_k && slots_k % wk != 0))
        continue;
    }
    warp_mn = wm;
    warp_k = wk;
    return true;
  }
  return false;
}

} // namespace hcu
} // namespace tl
} // namespace tvm

#endif
