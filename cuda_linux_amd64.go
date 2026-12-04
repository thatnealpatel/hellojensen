package hellojensen

import "C"
import (
	"runtime/cgo"
	"sync"
	"unsafe"
)

//cgo:dynload driver
//cgo:func driver.init cuInit
//cgo:func driver.deviceGet cuDeviceGet
//cgo:func driver.ctxCreate cuCtxCreate_v2
//cgo:func driver.ctxDestroy cuCtxDestroy_v2
//cgo:func driver.moduleLoadData cuModuleLoadData
//cgo:func driver.moduleGetFunction cuModuleGetFunction
//cgo:func driver.memAlloc cuMemAlloc_v2
//cgo:func driver.memcpyHtoD cuMemcpyHtoD_v2
//cgo:func driver.memcpyDtoH cuMemcpyDtoH_v2
//cgo:func driver.launchKernel cuLaunchKernel
//cgo:func driver.ctxSynchronize cuCtxSynchronize

type driver struct{ cgo.Library }

// The loader keeps the library open for the lifetime of the process.
var openDriver = sync.OnceValues(func() (*driver, error) { return cgo.Open[driver]("libcuda.so.1") })

func (*driver) init(flags uint32) int32
func (*driver) deviceGet(device *int32, ordinal int32) int32
func (*driver) ctxCreate(ctx *uintptr, flags uint32, device int32) int32
func (*driver) ctxDestroy(ctx uintptr) int32
func (*driver) moduleLoadData(module *uintptr, image *byte) int32
func (*driver) moduleGetFunction(fn *uintptr, module uintptr, name *byte) int32
func (*driver) memAlloc(ptr *uint64, bytes uint64) int32
func (*driver) memcpyHtoD(dst uint64, src *uint32, bytes uint64) int32
func (*driver) memcpyDtoH(dst *uint32, src uint64, bytes uint64) int32
func (*driver) launchKernel(fn uintptr, gx, gy, gz, bx, by, bz, sharedBytes uint32, stream uintptr, params, extra *unsafe.Pointer) int32
func (*driver) ctxSynchronize() int32
