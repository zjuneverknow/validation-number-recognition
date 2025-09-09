def four_digit_to_40_onehot(input_number):
    """
    将四位数字转换为40位的one-hot编码。

    参数:
    input_number: 一个四位数字（可以是整数或字符串）

    返回:
    一个包含40个元素的列表（one-hot编码）
    """
    # 将输入转换为字符串，并确保长度为4
    num_str = str(input_number)
    #print(num_str,len(num_str))
    if len(num_str) != 4:
        raise ValueError("输入必须是四位数字")

    # 初始化一个空列表用于存储最终的40位编码
    onehot_40 = []

    for digit_char in num_str:
        digit = int(digit_char)
        # 检查数字是否在0-9之间
        if digit < 0 or digit > 9:
            raise ValueError("每位数字必须在0-9之间")

        # 生成当前数字的10位one-hot编码
        onehot_10 = [1 if i == digit else 0 for i in range(10)]
        # 将生成的10位编码添加到总列表中
        onehot_40.extend(onehot_10)

    return onehot_40