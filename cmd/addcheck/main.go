package main

import (
	"fmt"
	"log"
	"math/rand/v2"

	"patel.codes/hellojensen"
)

func main() {
	log.SetFlags(0)
	const seed = 42
	rng := rand.New(rand.NewPCG(seed, 0))
	lengths := []int{255, 256, 257, 1025}
	for _, n := range lengths {
		a, b := make([]uint32, n), make([]uint32, n)
		for i := range a {
			a[i], b[i] = rng.Uint32(), rng.Uint32()
		}
		a[0], b[0] = 0xffffffff, 1
		want := make([]uint32, n)
		for i := range want {
			want[i] = a[i] + b[i]
		}

		got, err := hellojensen.Add(a, b)
		if err != nil {
			log.Fatalf("addcheck: length %d: Add: %v", n, err)
		}
		if len(got) != n {
			log.Fatalf("addcheck: length %d: got %d results, want %d", n, len(got), n)
		}
		for i, w := range want {
			if got[i] != w {
				log.Fatalf("addcheck: length %d, index %d: got %08x, want %08x", n, i, got[i], w)
			}
		}
	}
	fmt.Printf("addcheck: passed lengths %v (PCG seed %d, 0; uint32 wraparound checked)\n", lengths, seed)
}
