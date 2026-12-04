//go:build !benchcuda

package hellojensen

import (
	"errors"
	"flag"
	"simd/archsimd"
	"sync"
)

var matmulWorkers = flag.Int("matmul-workers", 1, "maximum workers for the AVX2 matmul benchmark")

const (
	matmulBlockRows = 32
	matmulBlockK    = 128
)

// withMatmul lends scratch to use. Call run serially during use; each run packs
// its own inputs and returns a result independent of the scratch.
func withMatmul(n int, use func(run func(a, b []float32) ([]float32, error)) error) error {
	if !archsimd.X86.AVX2() || !archsimd.X86.FMA() {
		return errors.New("AVX2 and FMA are required for matmul")
	}
	if *matmulWorkers < 1 {
		return errors.New("-matmul-workers must be positive")
	}
	rowTiles := (n + 3) / 4
	colTiles := (n + 15) / 16
	workers := min(*matmulWorkers, rowTiles)
	maxDepth := min(n, matmulBlockK)
	packedA := make([][4]float32, rowTiles*maxDepth)
	packedB := make([][16]float32, colTiles*n)
	return use(func(a, b []float32) ([]float32, error) {
		out := make([]float32, n*n)
		packMatmulB(packedB, b, n, colTiles)
		if workers == 1 {
			matmulRows(out, a, packedA, packedB, n, colTiles)
			return out, nil
		}

		work := func(w int) {
			lo, hi := w*rowTiles/workers, (w+1)*rowTiles/workers
			start, end := 4*lo*n, min(4*hi, n)*n
			matmulRows(out[start:end], a[start:end], packedA[lo*maxDepth:hi*maxDepth], packedB, n, colTiles)
		}
		var wg sync.WaitGroup
		for w := 1; w < workers; w++ {
			wg.Go(func() { work(w) })
		}
		work(0)
		wg.Wait()
		return out, nil
	})
}

// B is shared read-only after packing, indexed by K block, column tile,
// then K within the block. Only the last column tile needs padding.
func packMatmulB(packed [][16]float32, b []float32, n, colTiles int) {
	for k := 0; k < n; k += matmulBlockK {
		depth := min(matmulBlockK, n-k)
		for t := range colTiles {
			j := 16 * t
			panel := packed[k*colTiles+t*depth:][:depth]
			if j+16 <= n {
				for p := range panel {
					panel[p] = [16]float32(b[(k+p)*n+j:])
				}
			} else {
				for p := range panel {
					clear(panel[p][n-j:])
					copy(panel[p][:], b[(k+p)*n+j:(k+p+1)*n])
				}
			}
		}
	}
}

// A interleaves four rows at each K step so the kernel can broadcast four
// adjacent scalars rather than reading from four strided streams.
func packMatmulA(packed [][4]float32, a []float32, n, rows, k, depth int) {
	for i := 0; i < rows; i += 4 {
		panel := packed[i/4*depth:][:depth]
		if i+4 <= rows {
			a0 := a[(i+0)*n+k:][:depth]
			a1 := a[(i+1)*n+k:][:depth]
			a2 := a[(i+2)*n+k:][:depth]
			a3 := a[(i+3)*n+k:][:depth]
			for p := range panel {
				panel[p] = [4]float32{a0[p], a1[p], a2[p], a3[p]}
			}
		} else {
			clear(panel)
			for r := i; r < rows; r++ {
				for p, x := range a[r*n+k:][:depth] {
					panel[p][r-i] = x
				}
			}
		}
	}
}

func matmulRows(dst, a []float32, packedA [][4]float32, packedB [][16]float32, n, colTiles int) {
	rows := len(dst) / n
	for k := 0; k < n; k += matmulBlockK {
		depth := min(matmulBlockK, n-k)
		packMatmulA(packedA, a, n, rows, k, depth)
		for i := 0; i < rows; i += matmulBlockRows {
			for j := 0; j < n; j += 16 {
				bp := packedB[k*colTiles+j/16*depth:][:depth]
				for r := i; r < min(i+matmulBlockRows, rows); r += 4 {
					ap := packedA[r/4*depth:][:depth]
					c := dst[r*n+j:]
					if r+4 <= rows && j+16 <= n {
						matmulTile4x16(c, n, ap, bp)
					} else {
						matmulEdge(c, n, min(rows-r, 4), min(n-j, 16), ap, bp)
					}
				}
			}
		}
	}
}

// Edge tiles compute with the same padded panels but copy only valid output
// elements, including any sums from preceding K blocks.
func matmulEdge(dst []float32, stride, rows, cols int, a [][4]float32, b [][16]float32) {
	var tile [4 * 16]float32
	for r := range rows {
		copy(tile[r*16:], dst[r*stride:][:cols])
	}
	matmulTile4x16(tile[:], 16, a, b)
	for r := range rows {
		copy(dst[r*stride:][:cols], tile[r*16:])
	}
}

func matmulTile4x16(dst []float32, stride int, a [][4]float32, b [][16]float32) {
	d0 := (*[16]float32)(dst)
	d1 := (*[16]float32)(dst[stride:])
	d2 := (*[16]float32)(dst[2*stride:])
	d3 := (*[16]float32)(dst[3*stride:])
	c00 := archsimd.LoadFloat32x8Array((*[8]float32)(d0[:8]))
	c01 := archsimd.LoadFloat32x8Array((*[8]float32)(d0[8:]))
	c10 := archsimd.LoadFloat32x8Array((*[8]float32)(d1[:8]))
	c11 := archsimd.LoadFloat32x8Array((*[8]float32)(d1[8:]))
	c20 := archsimd.LoadFloat32x8Array((*[8]float32)(d2[:8]))
	c21 := archsimd.LoadFloat32x8Array((*[8]float32)(d2[8:]))
	c30 := archsimd.LoadFloat32x8Array((*[8]float32)(d3[:8]))
	c31 := archsimd.LoadFloat32x8Array((*[8]float32)(d3[8:]))

	b = b[:len(a)]
	for p, x := range a {
		b0 := archsimd.LoadFloat32x8Array((*[8]float32)(b[p][:8]))
		b1 := archsimd.LoadFloat32x8Array((*[8]float32)(b[p][8:]))
		a0 := archsimd.BroadcastFloat32x8(x[0])
		c00 = a0.MulAdd(b0, c00)
		c01 = a0.MulAdd(b1, c01)
		a1 := archsimd.BroadcastFloat32x8(x[1])
		c10 = a1.MulAdd(b0, c10)
		c11 = a1.MulAdd(b1, c11)
		a2 := archsimd.BroadcastFloat32x8(x[2])
		c20 = a2.MulAdd(b0, c20)
		c21 = a2.MulAdd(b1, c21)
		a3 := archsimd.BroadcastFloat32x8(x[3])
		c30 = a3.MulAdd(b0, c30)
		c31 = a3.MulAdd(b1, c31)
	}

	c00.StoreArray((*[8]float32)(d0[:8]))
	c01.StoreArray((*[8]float32)(d0[8:]))
	c10.StoreArray((*[8]float32)(d1[:8]))
	c11.StoreArray((*[8]float32)(d1[8:]))
	c20.StoreArray((*[8]float32)(d2[:8]))
	c21.StoreArray((*[8]float32)(d2[8:]))
	c30.StoreArray((*[8]float32)(d3[:8]))
	c31.StoreArray((*[8]float32)(d3[8:]))
}
