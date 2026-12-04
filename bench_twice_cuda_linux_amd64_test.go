//go:build benchcuda

package hellojensen

import (
	"runtime"
	"unsafe"
)

// withAddTwice requires nonempty inputs of length n. It calls use on the
// calling goroutine and locked OS thread. run must be called synchronously
// during use on that same goroutine and must not be retained afterward.
func withAddTwice(n int, use func(run func(a, b, c []uint32) ([]uint32, error)) error) error {
	return withAddContext(uint64(n), func(ctx *addContext) error {
		d, bytes := ctx.d, ctx.bytes
		var mem [5]uint64 // CUdeviceptrs for a, b, tmp, c, and out.
		for j := range mem {
			if err := check("cuMemAlloc_v2", d.memAlloc(&mem[j], bytes)); err != nil {
				return err
			}
		}

		// CUDA copies argument values
		// during each launch. Keep their
		// storage pinned throughout use, and
		// the pointer arrays in distinct
		// allocations: the binding checks the
		// whole allocation for unpinned Go
		// pointers.
		length := uint32(n)
		var pins runtime.Pinner
		pins.Pin(&mem[0])
		pins.Pin(&length)
		defer pins.Unpin()
		first := &[4]unsafe.Pointer{unsafe.Pointer(&mem[0]), unsafe.Pointer(&mem[1]), unsafe.Pointer(&mem[2]), unsafe.Pointer(&length)}
		second := &[4]unsafe.Pointer{unsafe.Pointer(&mem[2]), unsafe.Pointer(&mem[3]), unsafe.Pointer(&mem[4]), unsafe.Pointer(&length)}
		var tmp []uint32
		if roundTripTmp {
			tmp = make([]uint32, n)
		}

		return use(func(a, b, c []uint32) ([]uint32, error) {
			if err := check("cuMemcpyHtoD_v2(a)", d.memcpyHtoD(mem[0], &a[0], bytes)); err != nil {
				return nil, err
			}
			if err := check("cuMemcpyHtoD_v2(b)", d.memcpyHtoD(mem[1], &b[0], bytes)); err != nil {
				return nil, err
			}
			if err := check("cuMemcpyHtoD_v2(c)", d.memcpyHtoD(mem[3], &c[0], bytes)); err != nil {
				return nil, err
			}
			if err := ctx.launch(first); err != nil {
				return nil, err
			}
			if roundTripTmp {
				if err := check("cuMemcpyDtoH_v2(tmp)", d.memcpyDtoH(&tmp[0], mem[2], bytes)); err != nil {
					return nil, err
				}
				if err := check("cuMemcpyHtoD_v2(tmp)", d.memcpyHtoD(mem[2], &tmp[0], bytes)); err != nil {
					return nil, err
				}
			}
			// Stream 0 orders the dependent launches
			// without an explicit sync.
			if err := ctx.launch(second); err != nil {
				return nil, err
			}
			if err := check("cuCtxSynchronize", d.ctxSynchronize()); err != nil {
				return nil, err
			}
			out := make([]uint32, n)
			if err := check("cuMemcpyDtoH_v2", d.memcpyDtoH(&out[0], mem[4], bytes)); err != nil {
				return nil, err
			}
			return out, nil
		})
	})
}
