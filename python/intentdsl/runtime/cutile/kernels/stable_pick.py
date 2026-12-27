@ct.function
def pick_earlier_max(x, i, payload_x, y, j, payload_y):
    left = (x > y) | ((x == y) & (i < j))
    return ct.where(left, x, y), ct.where(left, i, j), ct.where(left, payload_x, payload_y)
