class Matrix: 
    def __init__(self, data):
        self.data = [list(row) for row in data]# Данные
        self.rows = len(self.data)# Строки
        self.cols = len(self.data[0])# Столбцы
        self.shape = (self.rows, self.cols)# Кортеж по типу (4, 3) для матрицы (4х3)
        
    def matmul(self, other):
        if self.cols != other.rows:
            raise ValueError(
                f"Cannot multiply shapes {self.shape} and {other.shape}: "
                f"inner dimensions {self.cols} != {other.rows}"
            )
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def __matmul__(self, other):
        return self.matmul(other)
        
    def __add__(self, other):
        # Случай 1: формы совпадают -> берём поэлментно
        if other.shape == self.shape:
            return Matrix([[self.data[i][j] + other.data[i][j] for j in range(self.cols)] for i in range(self.rows)])
        # Случай 2: bias-столбец (N x 1), строк столько же
        if other.cols == 1 and other.rows == self.rows:
            return Matrix([[self.data[i][j] + other.data[0][j] for j in range(self.cols)] for i in range(self.rows)])
        if other.rows == 1 and other.cols == self.cols:
            return Matrix([[self.data[i][j] + other.data[i][0] for j in range(self.cols)] for i in range(self.rows)])
        raise ValueError(f"Cannot add shapes {self.shape} and {other.shape}")
    
def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

if __name__ == "__main__":
    W = Matrix([[1, 0, 0], [0, 1, 0]])
    x = Matrix([[2], [-7], [4]])
    b = Matrix([[0.1], [-0.5]])

    z = W @ x
    print("W @ x  =", z.data)          # ждём [[2], [-7]]
    print("+ b    =", (z + b).data)    # ждём [[2.1], [-7.5]]
    print("relu   =", relu_matrix(z + b).data)  # ждём [[2.1], [0]]

    try:
        Matrix([[1, 2]]) @ Matrix([[1, 2]])
    except ValueError as e:
        print("OK, поймали:", e)