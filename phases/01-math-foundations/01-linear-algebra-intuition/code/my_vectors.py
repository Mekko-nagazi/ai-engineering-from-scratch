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

class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))
        
    def __matmul__(self, other):
        return Vector([sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                       for i in range(self.shape[0])])
    
    def __repr__(self):
        return f"Матрица({self.rows})"
    
rotation_90 = Matrix([[0, -1],
                      [1,  0]])
point = Vector([3, 1])

print("Было:", point)
print("Стало:", rotation_90 @ point)        