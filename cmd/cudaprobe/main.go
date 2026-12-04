package main

import "C"
import (
	"bytes"
	"fmt"
	"log"
	"runtime/cgo"
)

//cgo:dynload driver
//cgo:func driver.init cuInit
//cgo:func driver.deviceGet cuDeviceGet
//cgo:func driver.deviceGetName cuDeviceGetName

type driver struct {
	cgo.Library
}

func (*driver) init(flags uint32) int32
func (*driver) deviceGet(device *int32, ordinal int32) int32
func (*driver) deviceGetName(name *byte, length int32, device int32) int32

func main() {
	log.SetFlags(0)
	d, err := cgo.Open[driver]("libcuda.so.1")
	if err != nil {
		log.Fatalf("open libcuda.so.1: %v", err)
	}
	if rc := d.init(0); rc != 0 {
		log.Fatalf("cuInit: CUresult %d", rc)
	}
	var device int32
	if rc := d.deviceGet(&device, 0); rc != 0 {
		log.Fatalf("cuDeviceGet(0): CUresult %d", rc)
	}
	var name [256]byte
	if rc := d.deviceGetName(&name[0], int32(len(name)), device); rc != 0 {
		log.Fatalf("cuDeviceGetName: CUresult %d", rc)
	}
	s, _, _ := bytes.Cut(name[:], []byte{0})
	fmt.Printf("CUDA device 0: %s\n", s)
}
