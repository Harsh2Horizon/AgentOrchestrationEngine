package memory

import (
	"context"
	"hash/fnv"
	"math"
	"strings"
	"unicode"
)

// Embedder turns text into a vector for similarity search. Plug in a real
// embedding API (OpenAI embeddings, Voyage, ...) behind this interface for
// production-quality recall; HashingEmbedder is the dependency-free default.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// HashingEmbedder is a deterministic local embedder: lowercased word + bigram
// feature hashing into a fixed-size vector, L2-normalized. It has no notion
// of semantics — synonyms don't cluster — but it is stable, fast, needs no
// network, and gives usable lexical-overlap recall for tests and offline use.
type HashingEmbedder struct {
	Dim int // default 256
}

var _ Embedder = HashingEmbedder{}

func (e HashingEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	dim := e.Dim
	if dim <= 0 {
		dim = 256
	}
	vec := make([]float32, dim)
	words := tokenize(text)
	add := func(feature string, weight float32) {
		h := fnv.New32a()
		h.Write([]byte(feature))
		idx := int(h.Sum32()) % dim
		if idx < 0 {
			idx += dim
		}
		// A second hash decides the sign, which keeps colliding features
		// from only ever reinforcing each other.
		h2 := fnv.New32()
		h2.Write([]byte(feature))
		if h2.Sum32()%2 == 0 {
			weight = -weight
		}
		vec[idx] += weight
	}
	for i, w := range words {
		add(w, 1)
		if i > 0 {
			add(words[i-1]+"_"+w, 0.5)
		}
	}
	var norm float64
	for _, v := range vec {
		norm += float64(v) * float64(v)
	}
	if norm > 0 {
		n := float32(math.Sqrt(norm))
		for i := range vec {
			vec[i] /= n
		}
	}
	return vec, nil
}

func tokenize(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
}
