//go:build benchcuda

package hellojensen

import (
	_ "embed"
	"runtime"
	"unsafe"
)

//go:embed matmul.ptx
var matmulPTX string

// withMatmul requires 1 <= n <= 2048 and square, row-major inputs of length
// n*n. Call run synchronously on the same goroutine during use; do not retain
// it afterward.
func withMatmul(n int, use func(run func(a, b []float32) ([]float32, error)) error) error {
	const blockX, blockY = 32, 8
	const tileCols, tileRows = 64, 32
	gx, gy := uint32((n+tileCols-1)/tileCols), uint32((n+tileRows-1)/tileRows)
	size := n * n
	bytes := uint64(size) * 4
	return withKernel(matmulPTX, "matmul_f32", func(d *driver, fn uintptr) error {
		var mem [3]uint64 // CUdeviceptrs for A, B, C, in parameter order.
		for i := range mem {
			if err := check("cuMemAlloc_v2", d.memAlloc(&mem[i], bytes)); err != nil {
				return err
			}
		}

		// Keep the launch arguments pinned
		// across use. The pointer array must
		// be separate so the binding checks
		// no other Go pointers.
		dim := uint32(n)
		var pins runtime.Pinner
		pins.Pin(&mem[0])
		pins.Pin(&dim)
		defer pins.Unpin()
		params := &[4]unsafe.Pointer{unsafe.Pointer(&mem[0]), unsafe.Pointer(&mem[1]), unsafe.Pointer(&mem[2]), unsafe.Pointer(&dim)}

		return use(func(a, b []float32) ([]float32, error) {
			if err := check("cuMemcpyHtoD_v2(a)", d.memcpyHtoD(mem[0], (*uint32)(unsafe.Pointer(&a[0])), bytes)); err != nil {
				return nil, err
			}
			if err := check("cuMemcpyHtoD_v2(b)", d.memcpyHtoD(mem[1], (*uint32)(unsafe.Pointer(&b[0])), bytes)); err != nil {
				return nil, err
			}
			if err := check("cuLaunchKernel", d.launchKernel(fn, gx, gy, 1, blockX, blockY, 1, 0, 0, &params[0], nil)); err != nil {
				return nil, err
			}
			if err := check("cuCtxSynchronize", d.ctxSynchronize()); err != nil {
				return nil, err
			}
			out := make([]float32, size)
			if err := check("cuMemcpyDtoH_v2", d.memcpyDtoH((*uint32)(unsafe.Pointer(&out[0])), mem[2], bytes)); err != nil {
				return nil, err
			}
			return out, nil
		})
	})
}
