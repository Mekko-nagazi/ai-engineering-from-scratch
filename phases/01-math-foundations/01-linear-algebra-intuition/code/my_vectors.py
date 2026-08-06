# my_vectors.py -- моя реализация вектора с нуля.

class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        if self.dim != other.dim:
            raise ValueError(f"Невозможно производить операции с веторами разной длины: {self.dim} и {other.dim}")
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __repr__(self):
        return f"Vector({self.components})"
    
    def dot(self, other):
        if self.dim != other.dim:
            raise ValueError(f"Невозможно производить операции с векторами разной длины: {self.dim} и {other.dim}")
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5
    
    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())
    
    def __sub__(self, other):
        if self.dim != other.dim:
            raise ValueError(f"Разная длина: {self.dim} и {other.dim}")
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))
        
    def __matmul__(self, other):
        return Vector([sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                       for i in range(self.shape[0])])
    
    def __repr__(self):
        return f"Матрица({self.rows})"
    
    
def rank(vectors):
    rows = [list(v.components) for v in vectors]
    dim = len(rows[0])
    r = 0
    for col in range(dim):
        pivot = None
        for i in range(r, len(rows)):
            if abs(rows[i][col]) > 1e-10:
                pivot = i
                break
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        scale = rows[r][col]
        rows[r] = [x / scale for x in rows[r]]
        for i in range(len(rows)):
            if i != r and abs(rows[i][col]) > 1e-10:
                f = rows[i][col]
                rows[i] = [rows[i][j] - f * rows[r][j] for j in range(dim)]
        r += 1
    return r


def is_linearly_independent(vectors):
    return rank(vectors) == len(vectors)

def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])

def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            w = w - project(w, u)
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal

if __name__ == "__main__":
    v1 = Vector([1, 0, 0])
    v2 = Vector([2, 0, 0])

    
    print(gram_schmidt([v1, v2]))