# کتابخانه‌های مورد نیاز را وارد می‌کنیم
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPRegressor
# هشدارها را نادیده می‌گیریم
# فایل ورودی را آپلود میکنیم
# هشدارها را نادیده می‌گیریم
warnings.filterwarnings('ignore')

# For Google Colab file upload
from google.colab import files
uploaded = files.upload()
data = pd.read_excel(next(iter(uploaded)), engine='openpyxl')
#اگر از گوگل کلب استفاده نکنیم  دریافت فایل به این صورت میباشد
# آدرس فایل اکسل
# file_path = 'water_quality.xlsx'
# data = pd.read_excel(file_path, engine='openpyxl')
# تعریف پارامترهای هدف (کیفیت آب) و ویژگی‌های اضافی (اقلیمی و هیدرولوژیکی)
# پارامترهای هدف (کیفیت آب)
target_params = ['TDS', 'PH', 'Hco3', 'Cl', 'So4', 'Ca', 'Mg', 'Na', 'K']

# ویژگی‌های اضافی (اقلیمی و هیدرولوژیکی)
climate_features = ['Ec', 'debi(m^3/s)', 'pr', 'pr-01', 'pr-02', 'pr-03']

print("Columns available in data:")
print(data.columns.tolist())

فقط ستون‌های مورد نیاز را نگه می‌داریم
# فقط ستون‌های مورد نیاز را نگه می‌داریم
needed_columns = target_params + climate_features + ['Sale abi']
available_columns = [col for col in needed_columns if col in data.columns]
data = data[available_columns]
داده‌ها را به عدد تبدیل می‌کنیم و سطرهای خالی را حذف میکنیم و ستون‌های تکراری را بررسی می‌کنیم  
# داده‌ها را به عدد تبدیل می‌کنیم
data = data.apply(pd.to_numeric, errors='coerce')
# سطرهای خالی را حذف می‌کنیم
data = data.dropna()

# ستون‌های تکراری را بررسی می‌کنیم
duplicate_cols = data.columns[data.columns.duplicated()].tolist()
if duplicate_cols:
    print(f"Duplicate columns: {duplicate_cols}")
    data = data.loc[:, ~data.columns.duplicated()]

print(f"\nNumber of samples after cleaning: {len(data)}")

# دیکشنری برای ذخیره پیش‌بینی‌های واقعی
actual_predictions = {}
حذف مقادیر پرت داده های با استفاده از قانون تجربی (Empirical Rule)
def remove_outliers_iqr_inplace(data, columns_to_check):
    """
    حذف مقادیر پرت با استفاده از روش IQR.
    این تابع DataFrame ورودی را به صورت "در محل" اصلاح می‌کند.

    Parameters:
    - data (pd.DataFrame): DataFrame ورودی که مستقیماً اصلاح خواهد شد.
    - columns_to_check (list): لیستی از نام ستون‌ها برای بررسی.
    """
    for column in columns_to_check:
        if column in data.columns:
            Q1 = data[column].quantile(0.25)
            Q3 = data[column].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR

            # پیدا کردن ایندکس ردیف‌های پرت
            outliers_index = data[(data[column] < lower_bound) | (data[column] > upper_bound)].index

            initial_count = len(data)
            data.drop(outliers_index, inplace=True)
            removed_count = initial_count - len(data)

            if removed_count > 0:
                print(f"Removed {removed_count} outliers from column '{column}'.")

    print(f"\nTotal samples after outlier removal: {len(data)}")

# این خطوط را دقیقاً در زیر کامنت مورد نظر در کد خود قرار دهید
print("Applying outlier removal...")
all_features = target_params + climate_features
remove_outliers_iqr_inplace(data, all_features)
print("Outlier removal completed. The 'data' variable has been updated.")
# یافتن اهیمت ویژگی ها

# اجرای مدل ها xgboost و gradientboost و Adaboost
# ماتریس اهمیت ویژگی
feature_importance_results = pd.DataFrame()

from sklearn.preprocessing import MinMaxScaler

def custom_r2_score(y_true, y_pred):
    """
    محاسبه R² با استفاده از فرمول مشخص شده:
    R² = (∑(yi - ȳ)(ŷi - ȳ))² / (∑(yi - ȳ)²)(∑(ŷi - ȳ)²)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # محاسبه میانگین مقادیر واقعی
    y_mean = np.mean(y_true)

    # محاسبه صورت کسر: مجموع حاصلضرب انحرافات
    numerator_sum = np.sum((y_true - y_mean) * (y_pred - y_mean))
    numerator = numerator_sum ** 2

    # محاسبه مخرج: حاصلضرب مجموع مربعات انحرافات
    sum_sq_true = np.sum((y_true - y_mean) ** 2)
    sum_sq_pred = np.sum((y_pred - y_mean) ** 2)
    denominator = sum_sq_true * sum_sq_pred

    # جلوگیری از تقسیم بر صفر
    if denominator == 0:
        return 0.0

    r2 = numerator / denominator
    return r2

def analyze_water_parameter(data, target_param):
    """
    تحلیل یک پارامتر کیفیت آب با استفاده از مدل‌های مختلف با نرمالایزیشن و Regularization
    """
    global feature_importance_results, actual_predictions

    # ویژگی‌های ورودی: همه پارامترها بجز پارامتر هدف
    input_features = [col for col in target_params if col != target_param and col in data.columns]
    input_features.extend([col for col in climate_features if col in data.columns])

    # ستون سال را از ویژگی‌های ورودی حذف می‌کنیم
    input_features = [col for col in input_features if col != 'Sale abi']

    print(f"\nFor parameter '{target_param}':")
    print(f"Input features: {input_features}")

    X = data[input_features]
    y = data[target_param]

    # تقسیم داده‌ها بر اساس سال
    if 'Sale abi' not in data.columns:
        raise ValueError("Year column (Sale abi) not found!")

    # داده‌ها را بر اساس سال مرتب می‌کنیم
    data_sorted = data.sort_values('Sale abi').reset_index(drop=True)
    min_year = data_sorted['Sale abi'].min()

    # انتخاب 15 سال اول داده‌ها
    max_analysis_year = min_year + 14  # 15 سال (0 تا 14)
    analysis_condition = data_sorted['Sale abi'] <= max_analysis_year
    analysis_data = data_sorted[analysis_condition].copy()

    if len(analysis_data) == 0:
        raise ValueError("No data available in the 15-year analysis period!")

    print(f"Analysis period: {min_year:.0f} to {max_analysis_year:.0f} (15 years)")
    print(f"Total samples in analysis period: {len(analysis_data)}")

    # محاسبه نقطه تقسیم: 80% برای آموزش، 20% برای تست
    total_samples = len(analysis_data)
    train_samples_count = int(total_samples * 0.8)

    # تقسیم‌بندی بر اساس ایندکس (که بر اساس سال مرتب شده)
    train_indexes = analysis_data.index[:train_samples_count].tolist()
    test_indexes = analysis_data.index[train_samples_count:].tolist()

    # محاسبه سال پایان آموزش و تست برای نمایش
    train_end_year = analysis_data.loc[train_indexes[-1], 'Sale abi'] if train_indexes else min_year
    test_end_year = analysis_data.loc[test_indexes[-1], 'Sale abi'] if test_indexes else train_end_year

    print(f"Training samples: {len(train_indexes)} (80% - Years: {min_year:.0f} to {train_end_year:.0f})")
    print(f"Testing samples: {len(test_indexes)} (20% - Years: {train_end_year:.0f} to {test_end_year:.0f})")

    if len(train_indexes) == 0 or len(test_indexes) == 0:
        raise ValueError("Insufficient data for training or testing!")

    # داده‌ها را آماده می‌کنیم
    X = data_sorted[input_features]
    y = data_sorted[target_param]

    # تقسیم داده‌ها
    X_train = X.iloc[train_indexes].values.astype(np.float32)
    X_test = X.iloc[test_indexes].values.astype(np.float32)
    y_train = y.iloc[train_indexes].values.astype(np.float32)
    y_test = y.iloc[test_indexes].values.astype(np.float32)

    # **نرمالایزیشن پارامتر هدف (y)**
    scaler_y = MinMaxScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    print(f"Training data dimensions: {X_train.shape}")
    print(f"Testing data dimensions: {X_test.shape}")
    print(f"Target parameter normalized using MinMaxScaler")

    # انتخاب 3 ویژگی مهم با RandomForest
    # برای انتخاب ویژگی، از y اصلی استفاده می‌کنیم
    rf_model = RandomForestRegressor(random_state=42)
    rf_model.fit(X_train, y_train)

    feature_importance = pd.Series(rf_model.feature_importances_, index=input_features)

    # **اصلاح مشکل اصلی: تعریف درست feature_importance_results**
    # تعریف تمام ویژگی‌های ممکن برای اولین بار
    if feature_importance_results.empty:
        all_possible_features = []
        for param in target_params:
            all_possible_features.extend([col for col in target_params if col != param and col in data.columns])
        all_possible_features.extend([col for col in climate_features if col in data.columns])
        all_possible_features = [col for col in all_possible_features if col != 'Sale abi']
        all_possible_features = sorted(list(set(all_possible_features)))

        # ایجاد DataFrame خالی با تمام ویژگی‌های ممکن
        feature_importance_results = pd.DataFrame(0.0, index=all_possible_features, columns=[])

    # اضافه کردن ستون جدید برای پارامتر فعلی
    feature_importance_results[target_param] = 0.0

    # پر کردن مقادیر اهمیت
    for feature in feature_importance.index:
        if feature in feature_importance_results.index:
            feature_importance_results.loc[feature, target_param] = feature_importance[feature]

    # 3 ویژگی مهم
    top_3_features = feature_importance.sort_values(ascending=False).head(3).index.tolist()

    print(f"Top 3 features: {top_3_features}")
    print(f"Importance values: {[round(float(feature_importance[f]), 3) for f in top_3_features]}")

    # شماره ستون‌های مهم
    important_feature_indexes = [input_features.index(col) for col in top_3_features]

    # ==========================================
    # 🔥 تعریف مدل‌های مختلف با Regularization + MLP
    # ==========================================
    ml_models = {
        'XGBoost': XGBRegressor(
            random_state=42,
            max_depth=3,              # محدود کردن عمق درخت (جلوگیری از overfitting)
            learning_rate=0.1,        # کاهش نرخ یادگیری
            n_estimators=100,         # تعداد مناسب درخت‌ها
            subsample=0.8,            # استفاده از 80% داده در هر تکرار
            colsample_bytree=0.8,     # استفاده از 80% ویژگی‌ها
            reg_alpha=0.1,            # L1 regularization
            reg_lambda=1.0,           # L2 regularization
            min_child_weight=3        # حداقل وزن برای split
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            random_state=42,
            max_depth=3,              # محدود کردن عمق درخت
            learning_rate=0.1,        # کاهش نرخ یادگیری
            n_estimators=100,         # تعداد مناسب
            subsample=0.8,            # استفاده از 80% داده
            min_samples_split=5,      # حداقل نمونه برای split
            min_samples_leaf=2        # حداقل نمونه در برگ
        ),
        'AdaBoost': AdaBoostRegressor(
            random_state=42,
            n_estimators=50,          # کاهش تعداد برای جلوگیری از overfitting
            learning_rate=0.5         # کاهش نرخ یادگیری
        ),
        'MLP': MLPRegressor( # Add MLPRegressor
            random_state=42,
            hidden_layer_sizes=(64, 32), # Example layers, tune as needed
            activation='relu',
            solver='adam',
            alpha=0.0001, # L2 regularization
            learning_rate='adaptive',
            max_iter=500, # Increase iterations if needed
            early_stopping=True, # Stop early if validation score improves
            n_iter_no_change=20 # Number of iterations with no improvement to wait
        )
    }

    analysis_results = []

    # ایجاد دیکشنری برای ذخیره پیش‌بینی‌های واقعی
    if target_param not in actual_predictions:
        actual_predictions[target_param] = {}

    # آموزش و ارزیابی هر مدل
    for model_name, model in ml_models.items():
        print(f"\nTraining {model_name} model with Regularization...")

        # آموزش مدل با 3 ویژگی مهم و داده‌های نرمالایز شده
        # برای MLP، نیاز به نرمالایزیشن X هم هست
        if model_name == 'MLP':
            scaler_X = MinMaxScaler()
            X_train_scaled = scaler_X.fit_transform(X_train[:, important_feature_indexes])
            X_test_scaled = scaler_X.transform(X_test[:, important_feature_indexes])
            model.fit(X_train_scaled, y_train_scaled)
        else:
             model.fit(X_train[:, important_feature_indexes], y_train_scaled)


        # ارزیابی روی داده‌های آموزش (با y نرمالایز شده)
        if model_name == 'MLP':
             train_predictions_scaled = model.predict(X_train_scaled)
        else:
             train_predictions_scaled = model.predict(X_train[:, important_feature_indexes])

        train_r2 = custom_r2_score(y_train_scaled, train_predictions_scaled)
        train_mse = mean_squared_error(y_train_scaled, train_predictions_scaled)
        train_mae = mean_absolute_error(y_train_scaled, train_predictions_scaled)

        # ذخیره پیش‌بینی‌های آموزش
        train_years = data_sorted['Sale abi'].iloc[train_indexes].values

        # نتایج آموزش (با متریک‌های نرمالایز شده)
        analysis_results.append({
            'Input Features': ', '.join(top_3_features),
            'Target Parameter': target_param,
            'Model': model_name,
            'Phase': 'Training',
            'Training End Year': int(train_end_year),
            'Testing End Year': int(test_end_year),
            'R²': round(train_r2, 3),
            'MSE': round(train_mse, 6),
            'MAE': round(train_mae, 6)
        })

        # ارزیابی روی داده‌های آزمایش (با y نرمالایز شده)
        if model_name == 'MLP':
            test_predictions_scaled = model.predict(X_test_scaled)
        else:
            test_predictions_scaled = model.predict(X_test[:, important_feature_indexes])

        test_r2 = custom_r2_score(y_test_scaled, test_predictions_scaled)
        test_mse = mean_squared_error(y_test_scaled, test_predictions_scaled)
        test_mae = mean_absolute_error(y_test_scaled, test_predictions_scaled)

        # ذخیره پیش‌بینی‌های آزمایش
        test_years = data_sorted['Sale abi'].iloc[test_indexes].values

        # **تبدیل پیش‌بینی‌ها به مقیاس اصلی برای ذخیره در actual_predictions**
        train_predictions_original = scaler_y.inverse_transform(train_predictions_scaled.reshape(-1, 1)).ravel()
        test_predictions_original = scaler_y.inverse_transform(test_predictions_scaled.reshape(-1, 1)).ravel()

        # ذخیره همه پیش‌بینی‌ها در دیکشنری (مقیاس اصلی برای نمودارها)
        actual_predictions[target_param][model_name] = {
            'train_years': train_years,
            'train_actual': y_train,
            'train_predicted': train_predictions_original,
            'test_years': test_years,
            'test_actual': y_test,
            'test_predicted': test_predictions_original,
            'train_end_year': train_end_year,
            'test_r2': test_r2,
            'features': top_3_features
        }

        # نتایج آزمایش (با متریک‌های نرمالایز شده)
        analysis_results.append({
            'Input Features': ', '.join(top_3_features),
            'Target Parameter': target_param,
            'Model': model_name,
            'Phase': 'Testing',
            'Training End Year': int(train_end_year),
            'Testing End Year': int(test_end_year),
            'R²': round(test_r2, 3),
            'MSE': round(test_mse, 6),
            'MAE': round(test_mae, 6)
        })

        print(f"Results for {model_name} with Regularization (normalized metrics):")
        print(f"  Training  → R²: {train_r2:.3f}, MSE: {train_mse:.6f}, MAE: {train_mae:.6f}")
        print(f"  Testing   → R²: {test_r2:.3f}, MSE: {test_mse:.6f}, MAE: {test_mae:.6f}")

    return pd.DataFrame(analysis_results)
رسم نمودارهای ستونی اهمیت ویژگی‌ها برای هر پارامتر
def create_feature_importance_bar_plots(feature_importance_results):
    """
    رسم نمودارهای ستونی اهمیت ویژگی‌ها برای هر پارامتر
    """
    print("Creating feature importance bar plots...")

    # تعداد پارامترها
    parameters = feature_importance_results.columns.tolist()
    n_params = len(parameters)

    # محاسبه تعداد سطر و ستون برای نمایش
    if n_params <= 3:
        rows, cols = 1, n_params
        figsize = (5 * n_params, 6)
    elif n_params <= 6:
        rows, cols = 2, 3
        figsize = (15, 10)
    else:
        rows, cols = 3, 3
        figsize = (15, 15)

    # ایجاد figure و subplots
    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    # اگر فقط یک پارامتر داریم
    if n_params == 1:
        axes = [axes]
    # اگر یک سطر داریم
    elif rows == 1:
        axes = axes
    # اگر چند سطر داریم
    else:
        axes = axes.flatten()

    plot_idx = 0
    for param in parameters:
        # داده‌های اهمیت برای این پارامتر
        importance_data = feature_importance_results[param].sort_values(ascending=False)

        # حذف ویژگی‌هایی با اهمیت صفر
        importance_data = importance_data[importance_data > 0]

        if len(importance_data) == 0:
            continue

        # انتخاب محور مناسب
        ax = axes[plot_idx] if n_params > 1 else axes[0]


        n_bars = len(importance_data)
        # نرمال‌سازی مقادیر اهمیت برای تعیین شدت رنگ
        min_val = importance_data.min()
        max_val = importance_data.max()

        # تولید رنگ‌ها
        import matplotlib.colors as mcolors
        cmap = mcolors.LinearSegmentedColormap.from_list("my_cmap", ["yellow", "orange", "red", "purple", "black"])
        normalized_values = (importance_data.values - min_val) / (max_val - min_val) if max_val != min_val else np.ones(
            n_bars) * 0.5
        colors = [cmap(norm_val) for norm_val in normalized_values]

        # رسم نمودار ستونی
        bars = ax.bar(range(len(importance_data)), importance_data.values,
                      color=colors, edgecolor='black', linewidth=0.8)

        # تنظیمات محور x
        ax.set_xticks(range(len(importance_data)))
        ax.set_xticklabels(importance_data.index, rotation=45, ha='right', fontsize=10)

        # تنظیمات محور y
        ax.set_ylabel('Importance Code', fontsize=12)
        ax.set_xlabel('Water Quality Parameters', fontsize=12)

        # عنوان نمودار
        ax.set_title(f'Features Importance Code for: {param}', fontsize=13, fontweight='bold', pad=15)

        # تنظیمات grid
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)

        # تنظیم حدود محور y
        max_val = importance_data.max()
        ax.set_ylim(0, max_val * 1.15)

        plot_idx += 1

    # مخفی کردن محورهای اضافی
    for i in range(plot_idx, len(axes)):
        if n_params > 1:
            axes[i].set_visible(False)

    # تنظیمات کلی
    plt.tight_layout(pad=2.0)

    # ذخیره نمودار
    plt.savefig('feature_importance_bar_plots.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.show()

    print("Feature importance bar plots saved as 'feature_importance_bar_plots.png'")
# رسم نمودارهای سری زمانی همه پارامترها بر اساس تعداد نمونه‌ها
def calculate_lp_metric(actual_metrics, ideal_metrics, m=4):
    """
    محاسبه متریک LP (Learning Performance) برای انتخاب بهترین مدل

    Parameters:
    actual_metrics: dict - مقادیر واقعی معیارها {'R²': 0.85, 'MSE': 0.02, 'MAE': 0.1}
    ideal_metrics: dict - مقادیر ایده‌آل معیارها {'R²': 1.0, 'MSE': 0.0, 'MAE': 0.0}
    m: int - پارامتر توان (پیش‌فرض 4)

    Returns:
    float - مقدار LP (کمتر بهتر است)
    """

    lp_sum = 0

    for metric_name in actual_metrics.keys():
        if metric_name in ideal_metrics:
            # محاسبه تفاوت مطلق
            difference = abs(actual_metrics[metric_name] - ideal_metrics[metric_name])
            # اضافه کردن توان m از تفاوت
            lp_sum += difference ** m

    # محاسبه ریشه m‌ام از مجموع
    lp_value = lp_sum ** (1/m)

    return lp_value


def create_combined_time_series_plots(final_results):
    """
    رسم نمودارهای سری زمانی همه پارامترها با استفاده از فرمول LP برای انتخاب بهترین مدل
    """
    print("Creating combined time series plots using LP formula for best model selection...")
    global actual_predictions

    # یافتن بهترین مدل برای هر پارامتر بر اساس فرمول LP
    test_results = final_results[final_results['Phase'] == 'Testing'].copy()

    best_models_info = []

    for param in test_results['Target Parameter'].unique():
        param_results = test_results[test_results['Target Parameter'] == param].copy()

        # تعریف مقادیر ایده‌آل برای هر معیار (حذف Correlation)
        ideal_metrics = {
            'R²': 1.0,          # بهترین R² = 1
            'MSE': 0.0,         # بهترین MSE = 0
            'MAE': 0.0          # بهترین MAE = 0
        }

        # محاسبه LP برای هر مدل
        lp_scores = []

        for idx, row in param_results.iterrows():
            # مقادیر واقعی معیارها برای مدل فعلی (حذف Correlation)
            actual_metrics = {
                'R²': row['R²'],
                'MSE': row['MSE'],
                'MAE': row['MAE']
            }

            # محاسبه LP
            lp_score = calculate_lp_metric(actual_metrics, ideal_metrics, m=4)
            lp_scores.append(lp_score)

        # اضافه کردن LP scores به DataFrame
        param_results['LP_Score'] = lp_scores

        # یافتن بهترین مدل (کمترین LP)
        best_idx = param_results['LP_Score'].idxmin()
        best_model_row = param_results.loc[best_idx].copy()

        print(f"Parameter: {param}")
        print(f"Best Model: {best_model_row['Model']} with LP Score: {best_model_row['LP_Score']:.4f}")
        print(f"R²: {best_model_row['R²']:.3f}, MSE: {best_model_row['MSE']:.4f}, MAE: {best_model_row['MAE']:.4f}")
        print("-" * 50)

        best_models_info.append(best_model_row)

    best_models_info = pd.DataFrame(best_models_info)

    # تعداد پارامترها
    n_params = len(best_models_info)

    if n_params == 0:
        print("No parameters found for plotting!")
        return

    # محاسبه تعداد سطر و ستون برای نمایش
    if n_params <= 3:
        rows, cols = 1, n_params
        figsize = (6 * n_params, 6)
    elif n_params <= 6:
        rows, cols = 2, 3
        figsize = (18, 10)
    else:
        rows, cols = 3, 3
        figsize = (18, 15)

    # ایجاد figure و subplots
    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    # اگر فقط یک پارامتر داریم
    if n_params == 1:
        axes = [axes]
    # اگر یک سطر داریم
    elif rows == 1:
        axes = axes
    # اگر چند سطر داریم
    else:
        axes = axes.flatten()

    plot_idx = 0

    # برای هر پارامتر و بهترین مدلش
    for _, best_model_row in best_models_info.iterrows():
        param = best_model_row['Target Parameter']
        model_name = best_model_row['Model']

        print(f"Adding plot for parameter: {param} - Best model: {model_name}")

        # بررسی وجود پیش‌بینی‌ها در دیکشنری
        if param not in actual_predictions or model_name not in actual_predictions[param]:
            print(f"No predictions found for {param} - {model_name}")
            continue

        # گرفتن پیش‌بینی‌های واقعی از دیکشنری
        pred_data = actual_predictions[param][model_name]

        train_years = pred_data['train_years']
        train_actual = pred_data['train_actual']
        train_predicted = pred_data['train_predicted']
        test_years = pred_data['test_years']
        test_actual = pred_data['test_actual']
        test_predicted = pred_data['test_predicted']
        test_r2 = pred_data['test_r2']

        # محاسبه LP Score از جدول
        lp_score = best_model_row['LP_Score']


        # ایجاد شماره نمونه‌ها برای آموزش و آزمایش (برای رسم)
        train_sample_numbers = range(1, len(train_actual) + 1)
        test_sample_numbers = range(len(train_actual) + 1, len(train_actual) + len(test_actual) + 1)

        # انتخاب محور مناسب
        ax = axes[plot_idx] if n_params > 1 else axes[0]

        # رسم داده‌های آموزش - واقعی
        ax.plot(train_sample_numbers, train_actual, 'o-',
                color='red', markersize=3, linewidth=1.5,
                label=f'Actual (Training)', alpha=0.8)

        # رسم داده‌های آموزش - پیش‌بینی شده
        ax.plot(train_sample_numbers, train_predicted, 'o-',
                color='black', markersize=2, linewidth=1.2,
                label=f'Predicted (Training)', alpha=0.7)

        # رسم داده‌های آزمایش - واقعی
        ax.plot(test_sample_numbers, test_actual, 'o-',
                color='red', markersize=3, linewidth=1.5,
                label=f'Actual (Testing)', alpha=0.8)

        # رسم داده‌های آزمایش - پیش‌بینی شده
        ax.plot(test_sample_numbers, test_predicted, 'o-',
                color='blue', markersize=2, linewidth=1.2,
                label=f'Predicted (Testing)', alpha=0.7)

        # خط جداکننده بین آموزش و آزمایش
        ax.axvline(x=len(train_actual) + 0.5, color='orange',
                   linestyle='--', linewidth=2, alpha=0.8,
                   label='Train-Test Split')

        # تنظیمات محور
        ax.set_xlabel('Year', fontsize=10)
        ax.set_ylabel(f'{param}', fontsize=10)

        # عنوان نمودار با نمایش LP Score
        ax.set_title(f'{param} - {model_name}\nLP Score: {lp_score:.4f}, R²: {test_r2:.3f}',
                     fontsize=11, fontweight='bold', pad=10)

        # تنظیمات grid
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)

        # تنظیمات legend (فقط برای اولین نمودار)
        if plot_idx == 3 or plot_idx == 7:
          ax.legend(fontsize=8, loc=(0, 0.65), frameon=True,
                    fancybox=True, shadow=True, framealpha=0.1)
        else:
          ax.legend(fontsize=8, loc='lower left', frameon=True,
                    fancybox=True, shadow=True, framealpha=0.1)

        # تنظیمات محور x - نمایش سال‌ها به جای شماره نمونه‌ها
        all_years = np.concatenate([train_years, test_years])
        total_samples = len(train_actual) + len(test_actual)

        if total_samples > 0 and len(all_years) > 0:
            # ایجاد mapping بین شماره نمونه و سال
            all_sample_numbers = list(range(1, total_samples + 1))

            # انتخاب تعداد مناسبی از tick ها
            max_ticks = 8
            tick_step = max(1, total_samples // max_ticks)

            # انتخاب شماره نمونه‌ها برای نمایش
            selected_sample_indices = list(range(0, total_samples, tick_step))
            if selected_sample_indices[-1] != total_samples - 1:
                selected_sample_indices.append(total_samples - 1)

            # شماره نمونه‌های انتخاب شده
            selected_sample_numbers = [all_sample_numbers[i] for i in selected_sample_indices]
            # سال‌های مربوط به آن‌ها
            selected_years = [int(all_years[i]) for i in selected_sample_indices]

            # تنظیم tick ها
            ax.set_xticks(selected_sample_numbers)
            ax.set_xticklabels([str(year) for year in selected_years], fontsize=9, rotation=45)

        ax.tick_params(axis='y', labelsize=9)

        # اطلاعات اضافی در متن نمودار
        train_count = len(train_actual)
        test_count = len(test_actual)
        ax.text(0.02, 0.98, f'Train: {train_count} samples\nTest: {test_count} samples',
                transform=ax.transAxes, fontsize=8, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plot_idx += 1

    # مخفی کردن محورهای اضافی
    for i in range(plot_idx, len(axes)):
        if n_params > 1:
            axes[i].set_visible(False)

    # تنظیمات کلی
    plt.suptitle('Time Series Analysis - Best Models Selected by LP Formula',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # ذخیره نمودار
    plt.savefig('Combined_TimeSeries_BestModels_LP_Method.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.show()

    print("Combined time series plot using LP method saved as 'Combined_TimeSeries_BestModels_LP_Method.png'")

    # نمایش جدول بهترین مدل‌ها
    print("\n" + "="*80)
    print("BEST MODELS SELECTED BY LP FORMULA:")
    print("="*80)
    for _, row in best_models_info.iterrows():
        print(f"Parameter: {row['Target Parameter']}")
        print(f"Best Model: {row['Model']}")
        print(f"LP Score: {row['LP_Score']:.4f} (lower is better)")
        print(f"R²: {row['R²']:.3f} | MSE: {row['MSE']:.4f} | MAE: {row['MAE']:.4f}")
        print("-" * 80)

# نرمال‌سازی شاخص‌ها و یافتن بهترین مدل بر اساس امتیاز ترکیبی
def calculate_lp_metric(actual_metrics, ideal_metrics, m=4):
    """
    محاسبه متریک LP (Learning Performance) برای انتخاب بهترین مدل

    Parameters:
    actual_metrics: dict - مقادیر واقعی معیارها {'R²': 0.85, 'MSE': 0.02, 'MAE': 0.1}
    ideal_metrics: dict - مقادیر ایده‌آل معیارها {'R²': 1.0, 'MSE': 0.0, 'MAE': 0.0}
    m: int - پارامتر توان (پیش‌فرض 4)

    Returns:
    float - مقدار LP (کمتر بهتر است)
    """

    lp_sum = 0

    for metric_name in actual_metrics.keys():
        if metric_name in ideal_metrics:
            # محاسبه تفاوت مطلق
            difference = abs(actual_metrics[metric_name] - ideal_metrics[metric_name])
            # اضافه کردن توان m از تفاوت
            lp_sum += difference ** m

    # محاسبه ریشه m‌ام از مجموع
    lp_value = lp_sum ** (1/m)

    return lp_value


def normalize_metrics_and_find_best(final_results):
    """
    محاسبه LP Score و Ranking و تبدیل به فرمت جدول مطابق با تصویر

    Returns:
    restructured_df: DataFrame با ساختار جدید (مطابق تصویر)
    summary_df: خلاصه بهترین مدل‌ها
    """
    print("Finding best models using LP formula...")

    # تعریف مقادیر ایده‌آل
    ideal_metrics = {
        'R²': 1.0,
        'MSE': 0.0,
        'MAE': 0.0
    }

    # محاسبه LP Score برای تمام ردیف‌ها
    results_with_lp = final_results.copy()
    lp_scores_all = []

    for idx, row in results_with_lp.iterrows():
        actual_metrics = {
            'R²': row['R²'],
            'MSE': row['MSE'],
            'MAE': row['MAE']
        }
        lp_score = calculate_lp_metric(actual_metrics, ideal_metrics, m=4)
        lp_scores_all.append(round(lp_score, 4))

    results_with_lp['LP Score'] = lp_scores_all

    # ایجاد ساختار جدید مطابق با تصویر
    restructured_data = []

    # گروه‌بندی بر اساس Input Features و Target Parameter
    grouped = results_with_lp.groupby(['Input Features', 'Target Parameter'])

    for (input_features, target_param), group in grouped:
        # جدا کردن Training و Testing
        train_data = group[group['Phase'] == 'Training']
        test_data = group[group['Phase'] == 'Testing']

        # محاسبه Ranking برای Testing (بر اساس LP Score)
        if len(test_data) > 0:
            test_data = test_data.copy()
            test_data['Rank'] = test_data['LP Score'].rank(method='min').astype(int)

        # برای هر مدل، یک ردیف ایجاد می‌کنیم
        for model in group['Model'].unique():
            train_row = train_data[train_data['Model'] == model]
            test_row = test_data[test_data['Model'] == model]

            row_data = {
                'Input parameters': input_features,
                'Target parameters': target_param,
                'Models': model
            }

            # Training metrics
            if len(train_row) > 0:
                row_data['Training_R²'] = round(train_row.iloc[0]['R²'], 4)
                row_data['Training_MSE'] = round(train_row.iloc[0]['MSE'], 4)
                row_data['Training_MAE'] = round(train_row.iloc[0]['MAE'], 4)
            else:
                row_data['Training_R²'] = None
                row_data['Training_MSE'] = None
                row_data['Training_MAE'] = None

            # Testing metrics
            if len(test_row) > 0:
                row_data['Testing_R²'] = round(test_row.iloc[0]['R²'], 4)
                row_data['Testing_MSE'] = round(test_row.iloc[0]['MSE'], 4)
                row_data['Testing_MAE'] = round(test_row.iloc[0]['MAE'], 4)
                row_data['Rank'] = int(test_row.iloc[0]['Rank'])
            else:
                row_data['Testing_R²'] = None
                row_data['Testing_MSE'] = None
                row_data['Testing_MAE'] = None
                row_data['Rank'] = None

            restructured_data.append(row_data)

    # تبدیل به DataFrame
    restructured_df = pd.DataFrame(restructured_data)

    # مرتب‌سازی بر اساس Target Parameter و Rank
    restructured_df = restructured_df.sort_values(
        by=['Target parameters', 'Rank'],
        na_position='last'
    ).reset_index(drop=True)

    print("Data restructured to match table format.")

    # یافتن بهترین مدل‌ها (Rank = 1)
    best_models = []
    test_results = results_with_lp[results_with_lp['Phase'] == 'Testing'].copy()

    for param in test_results['Target Parameter'].unique():
        param_results = test_results[test_results['Target Parameter'] == param].copy()

        print(f"\nEvaluating parameter: {param}")
        print("-" * 40)

        # محاسبه Ranking
        param_results['Rank'] = param_results['LP Score'].rank(method='min').astype(int)

        # آماده‌سازی جزئیات مدل‌ها
        model_details = []
        for idx, row in param_results.iterrows():
            model_details.append({
                'Model': row['Model'],
                'LP_Score': row['LP Score'],
                'Rank': int(row['Rank']),
                'R²': row['R²'],
                'MSE': row['MSE'],
                'MAE': row['MAE'],
                'Distance_R²': abs(row['R²'] - ideal_metrics['R²']),
                'Distance_MSE': abs(row['MSE'] - ideal_metrics['MSE']),
                'Distance_MAE': abs(row['MAE'] - ideal_metrics['MAE'])
            })

        # یافتن بهترین مدل (کمترین LP)
        best_idx = param_results['LP Score'].idxmin()
        best_result = param_results.loc[best_idx]

        # نمایش جزئیات هر مدل
        print(f"\nModel Performance Details (LP Method):")
        print(f"{'Model':<20} {'Rank':<6} {'LP Score':<10} {'R²':<8} {'MSE':<10} {'MAE':<10}")
        print("-" * 70)

        for detail in sorted(model_details, key=lambda x: x['Rank']):
            print(f"{detail['Model']:<20} {detail['Rank']:<6} {detail['LP_Score']:<10.4f} {detail['R²']:<8.3f} {detail['MSE']:<10.4f} {detail['MAE']:<10.4f}")

        print(f"\nBest Model (Rank 1): {best_result['Model']} (LP Score: {best_result['LP Score']:.4f})")
        best_detail = next(d for d in model_details if d['Model'] == best_result['Model'])
        print(f"Individual Distances from Ideal:")
        print(f"  - R² distance: {best_detail['Distance_R²']:.3f}")
        print(f"  - MSE distance: {best_detail['Distance_MSE']:.4f}")
        print(f"  - MAE distance: {best_detail['Distance_MAE']:.4f}")

        # ذخیره اطلاعات بهترین مدل
        best_models.append({
            'Parameter': param,
            'Best Model': best_result['Model'],
            'Rank': int(best_result['Rank']),
            'LP Score': round(best_result['LP Score'], 4),
            'R² Score': round(best_result['R²'], 3),
            'MSE': round(best_result['MSE'], 4),
            'MAE': round(best_result['MAE'], 4)
        })

    # تبدیل به DataFrame
    summary_df = pd.DataFrame(best_models)

    print("\n" + "=" * 90)
    print("Best Model for Each Parameter (Selected by LP Formula):")
    print("=" * 90)
    print(summary_df[['Parameter', 'Best Model', 'Rank', 'LP Score', 'R² Score', 'MSE', 'MAE']].to_string(index=False))

    print(f"\nLP Formula: LP = [Σ|Wi - Wi*|^4]^(1/4)")
    print(f"Where Wi = actual metric value, Wi* = ideal metric value")
    print(f"Lower LP score indicates better overall performance (Rank 1 = Best)")

    # آمار کلی
    print(f"\nOverall Statistics:")
    print(f"Average LP Score: {summary_df['LP Score'].mean():.4f}")
    print(f"Best LP Score: {summary_df['LP Score'].min():.4f}")
    print(f"Worst LP Score: {summary_df['LP Score'].max():.4f}")

    # نمایش توزیع مدل‌های برتر
    model_counts = summary_df['Best Model'].value_counts()
    print(f"\nBest Model Distribution:")
    for model, count in model_counts.items():
        percentage = (count / len(summary_df)) * 100
        print(f"  {model}: {count} parameters ({percentage:.1f}%)")


    return restructured_df, summary_df
تحلیل همه پارامترها و هر پارامتر
# تحلیل همه پارامترها
all_analysis_results = []
available_target_params = [col for col in target_params if col in data.columns]

print(f"\nAvailable parameters: {available_target_params}")

# تحلیل هر پارامتر
for target_parameter in available_target_params:
    print(f"\n{'=' * 60}")
    print(f"Analyzing parameter: {target_parameter}")
    print(f"{'=' * 60}")

    try:
        parameter_results = analyze_water_parameter(data, target_parameter)
        all_analysis_results.append(parameter_results)

    except Exception as error:
        print(f"\nError analyzing {target_parameter}: {str(error)}")
        continue
ترکیب همه نتایج
# ترکیب همه نتایج
if all_analysis_results:
    final_analysis_results = pd.concat(all_analysis_results, ignore_index=True)

    # پر کردن جاهای خالی ماتریس اهمیت
    feature_importance_results = feature_importance_results.fillna(0)

    # نمایش نتایج اولیه (بدون LP Score)
    print("\n" + "=" * 80)
    print("Final results for all parameters:")
    print("=" * 80)
    print(final_analysis_results.to_string(index=False))

    # محاسبه LP Score و اضافه کردن به نتایج
    results_with_lp, best_models_summary = normalize_metrics_and_find_best(final_analysis_results)

    # نمایش نتایج با LP Score
    print("\n" + "=" * 80)
    print("Final results with LP Score:")
    print("=" * 80)
    print(results_with_lp.to_string(index=False))

    # ذخیره نتایج در فایل اکسل (با LP Score)
    with pd.ExcelWriter("water_quality_analysis_results.xlsx") as writer:
        results_with_lp.to_excel(writer, sheet_name='Model_Results', index=False)
        feature_importance_results.to_excel(writer, sheet_name='Feature_Importance_Matrix')

    print("\n" + "=" * 80)
    print("File 'water_quality_analysis_results.xlsx' saved.")
    print("This file contains two sheets:")
    print("1. Model_Results: Model results with LP Score for all parameters")
    print("2. Feature_Importance_Matrix: Feature importance matrix")
    print("=" * 80)

    # رسم نمودارهای ستونی اهمیت ویژگی‌ها با گرادیان سفید تا سیاه
    create_feature_importance_bar_plots(feature_importance_results)

    print("\nFeature importance plots with gradient (white to black) saved.")

    # نمایش ماتریس اهمیت ویژگی‌ها
    print("\n" + "=" * 80)
    print("Feature Importance Matrix:")
    print("=" * 80)
    print(feature_importance_results.round(3).to_string())

    # رسم نمودارهای ترکیبی در یک صفحه با پیش‌بینی‌های واقعی (نمونه محور و سال برچسب)
    print("\n" + "=" * 60)
    print("Creating combined time series plots with sample-based plotting and year labels...")
    print("=" * 60)
    create_combined_time_series_plots(final_analysis_results)

    print("\n" + "=" * 60)
    print("All analysis completed with sample-based plotting and year labels!")
    print("- Plots use sample numbers for positioning (continuous sequence)")
    print("- X-axis labels show corresponding years")
    print("- Each sample gets equal spacing regardless of time gaps")
    print("- Train-test split shown with vertical line")
    print("- Sample counts displayed in each plot")
    print("- Best models selected using LP (Learning Performance) scoring")
    print("- LP Score added to Excel file: water_quality_analysis_results.xlsx")
    print("=" * 60)

    # نمایش خلاصه‌ای از پیش‌بینی‌های ذخیره شده
    print("\n" + "=" * 60)
    print("Stored Predictions Summary:")
    print("=" * 60)
    for param in actual_predictions:
        print(f"\nParameter: {param}")
        for model in actual_predictions[param]:
            pred_data = actual_predictions[param][model]
            train_samples = len(pred_data['train_actual'])
            test_samples = len(pred_data['test_actual'])
            print(f"  - {model}: {train_samples} training + {test_samples} testing samples")
            print(f"    R² Score: {pred_data['test_r2']:.3f}")
            print(f"    Features: {', '.join(pred_data['features'])}")

else:
    print("\nNo results to display!")

print("\n" + "=" * 80)
print("Analysis complete!")
print("✓ Single Excel file with LP Score: water_quality_analysis_results.xlsx")
print("✓ Sample-based plotting with year labels")
print("✓ LP Formula: LP = [Σ|Wi - Wi*|^4]^(1/4)")
print("✓ Lower LP Score = Better overall performance")
print("✓ R² calculated using custom formula: R² = (∑(yi - ȳ)(ŷi - ȳ))² / (∑(yi - ȳ)²)(∑(ŷi - ȳ)²)")
print("=" * 80)
