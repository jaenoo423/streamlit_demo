import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go
from streamlit.components.v1 import html

# ---------- 页面配置 ----------
st.set_page_config(page_title="乳腺癌数据可视化作品集", layout="wide")

# ---------- 数据缓存 ----------
@st.cache_data
def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target').map({0: '恶性', 1: '良性'})
    df = pd.concat([X, y], axis=1)
    return df, data.feature_names, data.target_names

df, feature_names, target_names = load_data()

# ---------- 路径设置 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- 辅助函数：显示单张图片并居中（第二阶段用） ----------
def show_chart_centered(img_relative_path, caption, width=900):
    path = os.path.join(BASE_DIR, img_relative_path)
    if os.path.exists(path):
        # 使用三列布局，中间列放图片，实现居中，并让中间列占比更大
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.image(path, width=width)
            st.caption(caption)
    else:
        st.warning(f"文件 {img_relative_path} 未找到，请检查路径。")

# ---------- 侧边栏导航 ----------
st.sidebar.title("🧭 导航")
pages = [
    "📊 项目概览",
    "📁 第一阶段：Excel基础分析",
    "🐍 第二阶段：Python静态可视化",
    "⚡ 第三阶段：PyEcharts交互图表",
    "🎛️ 综合探索仪表盘"
]
choice = st.sidebar.radio("跳转至", pages)

# ==================== 页面1：项目概览 ====================
if choice == "📊 项目概览":
    st.title("🎗️ 乳腺癌数据可视化作品集")
    st.markdown("""
    本项目通过 **Excel → Python静态 → PyEcharts交互 → Streamlit仪表盘** 的递进路径，
    对 sklearn 乳腺癌数据集进行全方位可视化探索。
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🧬 样本总数", len(df))
    col2.metric("📐 特征数", len(feature_names))
    col3.metric("🔴 恶性样本", (df['target']=='恶性').sum())
    col4.metric("🟢 良性样本", (df['target']=='良性').sum())

    st.subheader("🔍 数据预览")
    st.dataframe(df.head(10))

    with st.expander("📖 点击展开数据集说明"):
        st.markdown("""
        - **来源**：sklearn.datasets.load_breast_cancer()
        - **样本量**：569条
        - **特征数**：30个数值特征（mean/error/worst各10个）
        - **目标**：二分类（恶性212条 / 良性357条）
        """)

    # 工具对比分析
    st.subheader("🛠️ 工具对比分析")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📊 Excel 基础图表**")
        st.write("✅ 优点：上手快，操作直观，适合快速探索和汇报。\n❌ 缺点：缺乏交互，图表样式有限，难以处理复杂多维数据。")
    with col2:
        st.markdown("**🐍 Python 静态可视化**")
        st.write("✅ 优点：可定制性强，支持大量统计图表，适合深度分析和论文发表。\n❌ 缺点：需编程，图表静态，无法交互调整。")
    with col3:
        st.markdown("**⚡ PyEcharts 交互式**")
        st.write("✅ 优点：交互丰富（悬停、筛选、缩放），适合探索性分析和演示。\n❌ 缺点：需生成HTML，对编程要求较高。")

# ==================== 页面2：Excel阶段 ====================
elif choice == "📁 第一阶段：Excel基础分析":
    st.title("📊 第一阶段：Excel 基础图表分析")
    st.markdown("本阶段利用 Excel 制作基础统计图表，并参考『图之典』选择合适图表类型。")

    # 描述统计
    st.subheader("📋 数据描述统计")
    st.markdown("下表展示了所有特征的均值、标准差、最小值、25%分位、中位数、75%分位和最大值。")
    stats_df = df.drop(columns=['target']).describe().T
    stats_df = stats_df.rename(columns={
        'mean': '均值',
        'std': '标准差',
        'min': '最小值',
        '25%': '25%分位',
        '50%': '中位数',
        '75%': '75%分位',
        'max': '最大值'
    })
    st.dataframe(stats_df, use_container_width=True)

    # 图表列表（6张，除图之典外），使用文档中的说明
    excel_charts = [
        {
            "file": "良恶性样本数量对比柱状图.png",
            "caption": "柱状图显示良性样本212例、恶性357例，良性占比略高，数据未严重失衡，后续建模无需额外修正。"
        },
        {
            "file": "平均半径的良恶性分组箱线图.png",
            "caption": "恶性中位数15.82显著高于良性11.27，且存在大量高半径异常值，半径越大癌变概率越高，区分能力极强。"
        },
        {
            "file": "平均细胞核半径分布直方图.png",
            "caption": "半径集中在11.21~13.32区间，高半径样本稀少且多为恶性，与箱线图结论一致。"
        },
        {
            "file": "平均细胞核面积分布直方图.png",
            "caption": "平均面积分布呈明显右偏态，良性样本面积较小且集中，恶性样本面积大且离散，与半径特征呈现相似规律，进一步证实细胞形态与恶性程度相关。"
        },
        {
            "file": "平均细胞核纹理分布直方图.png",
            "caption": "该直方图展示全部样本细胞核纹理区间频数，样本集中于 15.624~21.538 区间，纹理数值越高样本数量越少。"
        },
        {
            "file": "平均细胞核周长分布直方图.png",
            "caption": "周长峰值区间76.84~87.87，高周长样本稀少且癌变概率高，与半径、面积规律一致。"
        }
    ]

    # 每两个一组，并排显示
    for i in range(0, len(excel_charts), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j < len(excel_charts):
                chart = excel_charts[i + j]
                img_path = os.path.join("excel_output", chart["file"])
                path = os.path.join(BASE_DIR, img_path)
                with cols[j]:
                    if os.path.exists(path):
                        st.image(path, use_container_width=True)
                        st.caption(chart["caption"])
                    else:
                        st.warning(f"文件 {chart['file']} 未找到。")

    # 图之典截图单独显示（全宽）
    tuzhidian_path = os.path.join("excel_output", "图之典截图.jpg")
    if os.path.exists(os.path.join(BASE_DIR, tuzhidian_path)):
        st.subheader("📸 图之典参考截图")
        st.image(os.path.join(BASE_DIR, tuzhidian_path), use_container_width=True)
        st.caption("参考图之典，针对构成比采用柱状图（良性/恶性构成），分布特征用直方图，分组对比用箱线图（按「良性 / 恶性」两组做对比），确保图表类型与数据性质匹配。")
    else:
        st.info("若您有图之典截图，请放入 excel_output/ 并命名为 '图之典截图.png'。")

# ==================== 页面3：Python静态可视化 ====================
elif choice == "🐍 第二阶段：Python静态可视化":
    st.title("📈 第二阶段：Python静态可视化（Matplotlib/Seaborn）")
    st.markdown("使用 Python 完成深度静态图表，涵盖相关性、分布对比、多维展示、统计验证和模型诊断。")

    static_charts = [
        {
            "file": "1_相关性_全特征热力图.png",
            "caption": "热力图显示尺寸类特征（半径、面积、周长）高度正相关，存在严重多重共线性，建模前需降维或剔除冗余特征。"
        },
        {
            "file": "2_分布对比_多特征箱线合集.png",
            "caption": "6类代表性特征分组箱线显示，恶性样本中位数、上限均显著高于良性，且存在更多高值异常，组间差异明显。"
        },
        {
            "file": "3_多维展示_均值特征配对图.png",
            "caption": "该配对矩阵同时展示 10 个均值特征两两联合分布，蓝色散点代表良性、红色代表恶性，对角线为单特征分布密度曲线。大部分二维组合中良恶性样本存在清晰分割边界，多维度组合可进一步放大两类样本的区分度，说明多特征联合使用能有效提升肿瘤分类识别能力。"
        },
        {
            "file": "4_统计验证_带P值对比柱状图.png",
            "caption": "柱状图对比平均半径、面积、纹理三个核心特征的良恶性样本均值，并标注独立样本 T 检验 P 值，三个特征 P 值均远小于 0.05 显著性阈值，证明肉眼观测到的良恶性数值差距并非随机波动，两类样本在核心尺寸、纹理特征上存在具备统计学意义的真实差异，特征区分效果可靠。"
        },
        {
            "file": "5_模型诊断_混淆矩阵ROC.png",
            "caption": "左侧混淆矩阵展示逻辑回归测试集分类结果：59 个良性样本预测正确、4 例误判；101 个恶性样本预测正确、7 例误判，整体错分样本极少。右侧 ROC 曲线 AUC 值达 0.989，曲线大幅高于随机猜测对角线，说明基于均值特征构建的简单模型区分良恶性肿瘤的整体性能优异，分类识别能力极强。"
        }
    ]

    selected = st.selectbox("🔽 请选择要查看的静态图表", [c["file"] for c in static_charts])
    for chart in static_charts:
        if chart["file"] == selected:
            img_path = os.path.join("static_charts", chart["file"])
            show_chart_centered(img_path, chart["caption"], width=900)  # 放大图片

# ==================== 页面4：PyEcharts交互图表 ====================
elif choice == "⚡ 第三阶段：PyEcharts交互图表":
    st.title("✨ 第三阶段：PyEcharts 交互可视化")
    st.markdown("使用 PyEcharts 生成两个交互式 HTML 图表，具备悬浮提示、图例筛选、缩放、保存等丰富交互功能。")

    pyecharts_dir = os.path.join(BASE_DIR, "pyecharts_output")

    st.subheader("📌 图表一：PCA降维散点图")
    html_path1 = os.path.join(pyecharts_dir, "pca_scatter.html")
    if os.path.exists(html_path1):
        with open(html_path1, 'r', encoding='utf-8') as f:
            html_str1 = f.read()
        html(html_str1, height=650)
        st.caption("该图对高维特征PCA降维，蓝点恶性、黄绿点良性，悬浮显示精确坐标，图例可单类隐藏，拖拽框选放大，良性多居左、恶性偏右，聚类分界清晰。")
    else:
        st.warning("未找到 pca_scatter.html，请确保 pyecharts_output/ 目录存在该文件。")

    st.subheader("📌 图表二：重要特征并排箱线图")
    html_path2 = os.path.join(pyecharts_dir, "feature_boxplot.html")
    if os.path.exists(html_path2):
        with open(html_path2, 'r', encoding='utf-8') as f:
            html_str2 = f.read()
        html(html_str2, height=650)
        st.caption("选取方差最高5个特征，按恶性/良性并排箱体，悬浮显示五数统计，滑块滚动浏览，直观可见恶性肿瘤多数特征取值显著高于良性。")
    else:
        st.warning("未找到 feature_boxplot.html，请确保 pyecharts_output/ 目录存在该文件。")

# ==================== 页面5：综合仪表盘 ====================
elif choice == "🎛️ 综合探索仪表盘":
    st.title("🎛️ 综合探索仪表盘")
    st.markdown("动态选择特征和图表类型，实时查看分布与统计摘要。")

    selected_feature = st.selectbox("🔧 选择特征", feature_names)
    chart_type = st.radio("📊 图表类型", ["直方图", "箱线图", "小提琴图"])

    feature_data = df[selected_feature]
    target = df['target']

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔴 恶性样本统计")
        mal_data = feature_data[target=='恶性']
        st.write(f"数量：{len(mal_data)}")
        st.write(f"均值：{mal_data.mean():.2f}")
        st.write(f"标准差：{mal_data.std():.2f}")
    with col2:
        st.subheader("🟢 良性样本统计")
        ben_data = feature_data[target=='良性']
        st.write(f"数量：{len(ben_data)}")
        st.write(f"均值：{ben_data.mean():.2f}")
        st.write(f"标准差：{ben_data.std():.2f}")

    if chart_type == "直方图":
        fig = px.histogram(df, x=selected_feature, color='target', barmode='overlay',
                           title=f'{selected_feature} 分布直方图 (按类别)')
    elif chart_type == "箱线图":
        fig = px.box(df, x='target', y=selected_feature, color='target',
                     title=f'{selected_feature} 分组箱线图')
    else:
        fig = px.violin(df, x='target', y=selected_feature, color='target', box=True,
                        title=f'{selected_feature} 分组小提琴图')

    st.plotly_chart(fig, use_container_width=True)

    # 模型诊断
    st.subheader("📈 模型诊断（逻辑回归）")
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=['target']), df['target'].map({'恶性':0, '良性':1}), 
        test_size=0.2, random_state=42
    )
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    col_met1, col_met2 = st.columns(2)
    col_met1.metric("🎯 准确率", f"{acc:.2%}")
    col_met2.metric("📈 AUC", f"{auc:.2f}")

    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                       labels=dict(x="预测", y="真实", color="数量"),
                       x=['恶性', '良性'], y=['恶性', '良性'])
    fig_cm.update_layout(title="混淆矩阵")
    st.plotly_chart(fig_cm, use_container_width=True)

    st.caption("💡 综合仪表盘允许用户自由选择特征和图表类型，实时查看统计摘要，同时展示逻辑回归模型诊断结果，辅助理解特征对分类的有效性。")