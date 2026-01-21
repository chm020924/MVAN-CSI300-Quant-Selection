import os
import shutil
import requests
from bs4 import BeautifulSoup
import re
import time

# 定义路径
source_dir = r"E:\DesktopFiles\量化金融研究平台\股票数据\A股数据\20250715"
target_dir = r"E:\DesktopFiles\量化金融研究平台\A股量化选股与交易\沪深300选股实验\沪深300数据\raw"

# 确保目标文件夹存在
if not os.path.exists(target_dir):
    os.makedirs(target_dir)

def fetch_hs300_stocks_sina():
    """
    从新浪财经的多页获取最新的沪深300成分股列表
    返回股票代码列表
    """
    url_template = "https://vip.stock.finance.sina.com.cn/corp/view/vII_NewestComponent.php?page={}&indexid=000300"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    stock_codes = []
    
    for page in range(1, 9):  # 1到8页
        url = url_template.format(page)
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            response.encoding = 'gbk'  # 新浪财经使用GBK编码
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 查找所有<tr>标签，提取第一列<td>的文本作为股票代码
            rows = soup.find_all('tr')
            for row in rows[1:]:  # 跳过表头（假设第一行是表头）
                cols = row.find_all('td')
                if cols and len(cols) > 0:
                    code = cols[0].text.strip()  # 取第一列作为股票代码
                    if re.match(r'^\d{6}$', code):  # 验证6位数字代码
                        stock_codes.append(code)
            
            print(f"第 {page} 页抓取到 {len([c for c in stock_codes if c not in stock_codes[:len(stock_codes)-len([c for c in stock_codes if c not in stock_codes[:len(cols)]])]])} 个唯一股票代码")
            time.sleep(1)  # 避免请求过于频繁
            
        except Exception as e:
            print(f"获取第 {page} 页数据失败: {e}")
            continue
    
    if not stock_codes:
        print("未获取到任何沪深300成分股列表")
        return None
    return list(dict.fromkeys(stock_codes))  # 去除重复项

# 获取沪深300成分股列表
hs300_stocks = fetch_hs300_stocks_sina()

if hs300_stocks:
    # 获取源文件夹中的所有csv文件
    csv_files = [f for f in os.listdir(source_dir) if f.endswith('.csv')]
    
    # 筛选并复制沪深300成分股数据
    copied_count = 0
    for file in csv_files:
        # 提取文件名中的股票代码（假设格式为“代码_名称.csv”）
        stock_code = file.split('_')[0]
        
        # 检查是否为沪深300成分股
        if stock_code in hs300_stocks:
            source_path = os.path.join(source_dir, file)
            target_path = os.path.join(target_dir, file)
            
            # 复制文件
            try:
                shutil.copy2(source_path, target_path)
                print(f"已复制: {file}")
                copied_count += 1
            except Exception as e:
                print(f"复制文件 {file} 失败: {e}")
    
    print(f"沪深300数据筛选和复制完成！共复制 {copied_count} 个文件。")
else:
    print("无法获取沪深300成分股列表，请检查网络连接或手动提供列表。")