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
	err = withResidentAdd(a, b, func(r *residentAdd) error {
		if err := r.launchSync(); err != nil {
			return err
		}
		out = make([]uint32, len(a))
		return r.read(out)
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

type addContext struct {
	d      *driver
	fn     uintptr
	blocks uint32
	bytes  uint64
}

// residentAdd is usable only during its
// withResidentAdd callback. Keep the CUDA
// parameter array in its own allocation:
// the binding checks the whole allocation
// for unpinned Go pointers, and the
// driver pointer must not be part of it.
type residentAdd struct {
	*addContext
	out    uint64
	params *[4]unsafe.Pointer
}

// withAddContext calls use on a locked OS thread with a private
// context and loaded add kernel. The callback must not retain the
// context or use it from another goroutine.
func withAddContext(n uint64, use func(*addContext) error) error {
	blocks, err := blockCount(n)
	if err != nil {
		return err
	}
	return withKernel(addPTX, "add_u32", func(d *driver, fn uintptr) error {
		return use(&addContext{d: d, fn: fn, blocks: blocks, bytes: n * 4})
	})
}

// withKernel loads an entry in a private CUDA context and calls use on the
// locked OS thread.
func withKernel(ptx, name string, use func(*driver, uintptr) error) (err error) {
	d, err := openDriver()
	if err != nil {
		return fmt.Errorf("open libcuda.so.1: %w", err)
	}
	if err := check("cuInit", d.init(0)); err != nil {
		return err
	}
	var device int32
	if err := check("cuDeviceGet(0)", d.deviceGet(&device, 0)); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := check("cuCtxCreate_v2", d.ctxCreate(&ctx, 0, device)); err != nil {
		return err
	}
	// Destroying this private context
	// releases its module and all cuMemAlloc
	// buffers, including on partial failure,
	// and pops it from this thread.
	defer func() {
		if e := check("cuCtxDestroy_v2", d.ctxDestroy(ctx)); e != nil {
			err = errors.Join(err, e)
		}
	}()

	var mod, fn uintptr
	image := []byte(ptx + "\x00")
	if err := check("cuModuleLoadData", d.moduleLoadData(&mod, &image[0])); err != nil {
		return err
	}
	entry := []byte(name + "\x00")
	if err := check("cuModuleGetFunction("+name+")", d.moduleGetFunction(&fn, mod, &entry[0])); err != nil {
		return err
	}

	return use(d, fn)
}

// withResidentAdd requires equal, nonempty inputs of a supported size. It
// calls use synchronously on the calling goroutine and locked OS thread.
// The callback must not retain r or use it from another goroutine.
func withResidentAdd(a, b []uint32, use func(*residentAdd) error) error {
	return withAddContext(uint64(len(a)), func(ctx *addContext) error {
		d, bytes := ctx.d, ctx.bytes
		var mem [3]uint64 // CUdeviceptrs for a, b, and out, in PTX parameter order.
		for j := range mem {
			if err := check("cuMemAlloc_v2", d.memAlloc(&mem[j], bytes)); err != nil {
				return err
			}
		}
		if err := check("cuMemcpyHtoD_v2(a)", d.memcpyHtoD(mem[0], &a[0], bytes)); err != nil {
			return err
		}
		if err := check("cuMemcpyHtoD_v2(b)", d.memcpyHtoD(mem[1], &b[0], bytes)); err != nil {
			return err
		}

		// CUDA copies the pointed-to argument
		// values during cuLaunchKernel. Pin
		// the Go objects referenced by the
		// parameter array throughout the
		// callback.
		length := uint32(len(a))
		var pins runtime.Pinner
		pins.Pin(&mem[0])
		pins.Pin(&length)
		defer pins.Unpin()
		r := residentAdd{
			addContext: ctx, out: mem[2],
			params: &[4]unsafe.Pointer{unsafe.Pointer(&mem[0]), unsafe.Pointer(&mem[1]), unsafe.Pointer(&mem[2]), unsafe.Pointer(&length)},
		}
		return use(&r)
	})
}

func (r *addContext) launch(params *[4]unsafe.Pointer) error {
	return check("cuLaunchKernel", r.d.launchKernel(r.fn, r.blocks, 1, 1, blockWidth, 1, 1, 0, 0, &params[0], nil))
}

func (r *residentAdd) launchSync() error {
	if err := r.launch(r.params); err != nil {
		return err
	}
	return check("cuCtxSynchronize", r.d.ctxSynchronize())
}

// read copies the result into out, which must
// have the input length.
func (r *residentAdd) read(out []uint32) error {
	return check("cuMemcpyDtoH_v2", r.d.memcpyDtoH(&out[0], r.out, r.bytes))
}
