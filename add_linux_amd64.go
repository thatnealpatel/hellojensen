package hellojensen

import (
	_ "embed"
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

//go:embed add.ptx
var addPTX string

const blockWidth = 256

// Match Add.Supported and Add.blockCount
// without overflowing the round-up.
func blockCount(n uint64) (uint32, error) {
	if n >= 1<<32 {
		return 0, fmt.Errorf("Add: length %d does not fit uint32", n)
	}
	return uint32((n + blockWidth - 1) / blockWidth), nil
}

func check(call string, code int32) error {
	if code != 0 {
		return fmt.Errorf("%s: CUresult %d", call, code)
	}
	return nil
}

// Add returns the pointwise uint32 sum on CUDA
// device 0. Empty inputs need no driver.
func Add(a, b []uint32) (out []uint32, err error) {
	if len(a) != len(b) {
		return nil, fmt.Errorf("Add: unequal lengths %d and %d", len(a), len(b))
	}
	if len(a) == 0 {
		return []uint32{}, nil
	}
	n := uint64(len(a))
	blocks, err := blockCount(n)
	if err != nil {
		return nil, err
	}
	d, err := openDriver()
	if err != nil {
		return nil, fmt.Errorf("open libcuda.so.1: %w", err)
	}
	if err := check("cuInit", d.init(0)); err != nil {
		return nil, err
	}
	var device int32
	if err := check("cuDeviceGet(0)", d.deviceGet(&device, 0)); err != nil {
		return nil, err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := check("cuCtxCreate_v2", d.ctxCreate(&ctx, 0, device)); err != nil {
		return nil, err
	}
	// Destroying this private context
	// releases its module and all cuMemAlloc
	// buffers, including on partial failure,
	// and pops it from this thread.
	defer func() {
		if e := check("cuCtxDestroy_v2", d.ctxDestroy(ctx)); e != nil {
			out, err = nil, errors.Join(err, e)
		}
	}()

	var mod, fn uintptr
	image := []byte(addPTX + "\x00")
	if err := check("cuModuleLoadData", d.moduleLoadData(&mod, &image[0])); err != nil {
		return nil, err
	}
	name := []byte("add_u32\x00")
	if err := check("cuModuleGetFunction(add_u32)", d.moduleGetFunction(&fn, mod, &name[0])); err != nil {
		return nil, err
	}

	bytes := n * 4
	var mem [3]uint64 // CUdeviceptrs for a, b, and out, in PTX parameter order.
	for j := range mem {
		if err := check("cuMemAlloc_v2", d.memAlloc(&mem[j], bytes)); err != nil {
			return nil, err
		}
	}
	if err := check("cuMemcpyHtoD_v2(a)", d.memcpyHtoD(mem[0], &a[0], bytes)); err != nil {
		return nil, err
	}
	if err := check("cuMemcpyHtoD_v2(b)", d.memcpyHtoD(mem[1], &b[0], bytes)); err != nil {
		return nil, err
	}

	// CUDA copies the pointed-to argument
	// values during cuLaunchKernel. Pin the
	// Go objects referenced by the parameter
	// array across the binding call.
	length := uint32(n)
	var pins runtime.Pinner
	pins.Pin(&mem[0])
	pins.Pin(&length)
	defer pins.Unpin()
	params := [...]unsafe.Pointer{unsafe.Pointer(&mem[0]), unsafe.Pointer(&mem[1]), unsafe.Pointer(&mem[2]), unsafe.Pointer(&length)}
	if err := check("cuLaunchKernel", d.launchKernel(fn, blocks, 1, 1, blockWidth, 1, 1, 0, 0, &params[0], nil)); err != nil {
		return nil, err
	}
	if err := check("cuCtxSynchronize", d.ctxSynchronize()); err != nil {
		return nil, err
	}
	out = make([]uint32, len(a))
	if err := check("cuMemcpyDtoH_v2", d.memcpyDtoH(&out[0], mem[2], bytes)); err != nil {
		return nil, err
	}
	return out, nil
}
