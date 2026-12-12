import pandas as pd
from sqlalchemy import create_engine
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from phik import phik_matrix
import os
from dotenv import load_dotenv

class DataProcessor:

    def __init__(self):
        self.orders_data = None
        self.final_tickets_tenge_df = None
        self.user_profiles = None
        self.stats = {}

    def load_data(self):

        load_dotenv()

        db_config = { 
            'host': os.getenv('DB_HOST'),
            'db':   os.getenv('DB_NAME'),
            'port': os.getenv('DB_PORT'),
            'auth': os.getenv('DB_AUTH'),
            'user': os.getenv('DB_USER'),
            'pwd':  os.getenv('DB_PWD')
        }

        connection_string = 'postgresql://{}:{}@{}:{}/{}'.format(
            db_config['user'],
            db_config['pwd'],
            db_config['host'],
            db_config['port'],
            db_config['db'],
        )

        engine = create_engine(connection_string) 

        query = '''
            WITH set_config_precode AS (
            SELECT set_config('synchronize_seqscans', 'off', true)
            )
            SELECT
            user_id, 
            device_type_canonical,
            order_id,
            created_dt_msk as order_dt,
            created_ts_msk as order_ts,
            currency_code,
            revenue,
            tickets_count,
            created_dt_msk::date - LAG(created_dt_msk::date) OVER (PARTITION BY user_id ORDER BY created_dt_msk) as days_since_prev,
            event_id,
            event_name_code as event_name,
            event_type_main,
            service_name,
            region_name,
            city_name
            FROM
            afisha.purchases 
            INNER JOIN afisha.events 
            USING (event_id)
            INNER JOIN afisha.city
            USING (city_id)
            INNER JOIN afisha.regions
            USING (region_id)
            WHERE 
            device_type_canonical in ('mobile', 'desktop') AND
            event_type_main NOT IN ('фильм')
            ORDER BY user_id
        '''

        self.orders_data = pd.read_sql_query(query, con=engine)

        self.stats['cols_count'] = self.orders_data.shape[1]
        self.stats['rows_count'] = self.orders_data.shape[0]
        self.stats['na_share'] = round(self.orders_data['days_since_prev'].isna().mean() * 100, 1)

    def load_currency_rate(self):

        final_tickets_tenge_df_url = 'https://code.s3.yandex.net/datasets/final_tickets_tenge_df.csv'
        self.final_tickets_tenge_df = pd.read_csv(final_tickets_tenge_df_url)

    def data_preprocessing(self):

        if self.orders_data is None:
            print('orders_data is empty. Please call load_data()')
        
        if self.final_tickets_tenge_df is None:
            print('final_tickets_tenge_df is empty. Please call load_currency_rate()')

        if (self.orders_data is None) or (self.final_tickets_tenge_df is None):
            return
            
        self.final_tickets_tenge_df['data'] = pd.to_datetime(self.final_tickets_tenge_df['data'])

        self.orders_data = self.orders_data.merge(
            self.final_tickets_tenge_df[['data', 'nominal', 'curs']], 
            left_on='order_dt', 
            right_on='data', 
            how='left'
        )

        self.orders_data['revenue_rub'] = np.where(
            self.orders_data['currency_code'] == 'rub',
            self.orders_data['revenue'],
            self.orders_data['revenue'] / self.orders_data['nominal'] * self.orders_data['curs']
        )

        self.orders_data = self.orders_data.drop(columns=['data', 'nominal', 'curs'], errors='ignore')

        self.orders_data['device_type_canonical'] = self.orders_data['device_type_canonical'].astype('category')
        self.orders_data['currency_code'] = self.orders_data['currency_code'].astype('category')
        self.orders_data['event_type_main'] = self.orders_data['event_type_main'].astype('category')
        self.orders_data['tickets_count'] = pd.to_numeric(self.orders_data['tickets_count'], downcast = 'integer')
        self.orders_data['user_id'] = self.orders_data['user_id'].str.lower().str.strip()

        subset_col = ['user_id', 'event_id', 'tickets_count', 'revenue_rub', 'order_ts', 'device_type_canonical', 'service_name']
        self.stats['duplicates_count'] =  self.orders_data.duplicated(subset=subset_col).sum()
        self.stats['duplicates_share'] =  round(self.orders_data.duplicated(subset=subset_col).sum() / self.orders_data.shape[0] * 100, 3)
        self.orders_data = self.orders_data.drop_duplicates(subset_col, keep='first')

        notfiltered_size = self.orders_data.shape[0]

        quant99 = self.orders_data['revenue_rub'].quantile(0.99)
        self.orders_data = self.orders_data[self.orders_data['revenue_rub'] < quant99]
        self.orders_data = self.orders_data[self.orders_data['revenue_rub'] > 0]

        orders_data_revenue_rub_describe = self.orders_data['revenue_rub'].describe()
        self.stats['revenue_rub_25%'] = int(round(orders_data_revenue_rub_describe['25%'], 0))
        self.stats['revenue_rub_50%'] = int(round(orders_data_revenue_rub_describe['50%'], 0))
        self.stats['revenue_rub_75%'] = int(round(orders_data_revenue_rub_describe['75%'], 0))

        ti_quant99 = self.orders_data['tickets_count'].quantile(0.99)
        self.orders_data = self.orders_data[self.orders_data['tickets_count'] < ti_quant99]

        self.orders_data = self.orders_data.sort_values(by=['user_id', 'order_ts'])

        orders_data_tickets_count_describe = self.orders_data['tickets_count'].describe()
        
        self.stats['tickets_count_25%'] = int(round(orders_data_tickets_count_describe['25%'], 0))
        self.stats['tickets_count_50%'] = int(round(orders_data_tickets_count_describe['50%'], 0))
        self.stats['tickets_count_75%'] = int(round(orders_data_tickets_count_describe['75%'], 0))
        
        self.stats['filtered_total'] = int(round(orders_data_tickets_count_describe['count'], 0))
        self.stats['filtered_share'] = int(round(self.orders_data.shape[0] / notfiltered_size * 100, 0))


    def create_users_profile(self):

        if self.orders_data is None:
            print('orders_data is empty. Please call load_data()')
            return 

        self.user_profiles = self.orders_data.groupby('user_id').agg(
            first_order_date=('order_ts', 'first'),
            last_order_date=('order_ts', 'last'),
            first_order_device=('device_type_canonical', 'first'),
            first_order_region=('region_name', 'first'),
            first_order_event_type=('event_type_main', 'first'),
            total_orders=('user_id', 'count'),
            mean_revenue_rub=('revenue_rub', 'mean'),
            mean_time_between_orders=('days_since_prev', 'mean')
        ).reset_index()

        self.user_profiles['is_two'] = self.user_profiles['total_orders'] > 1

        total_orders_99 = self.user_profiles['total_orders'].quantile(0.99) 
        self.user_profiles = self.user_profiles[self.user_profiles['total_orders'] <= total_orders_99]

        time_between_99 = self.user_profiles['mean_time_between_orders'].quantile(0.99)
        self.user_profiles = self.user_profiles[(self.user_profiles['mean_time_between_orders'] <= time_between_99) | (self.user_profiles['mean_time_between_orders'].isna())]

        self.stats['profiles_count'] = self.user_profiles['user_id'].nunique()

        orders_count = self.user_profiles['total_orders'].sum()
        self.stats['mean_revenue_per_order'] = int(round((self.user_profiles['mean_revenue_rub'] * self.user_profiles['total_orders']).sum() / orders_count, 0))
        
        self.stats['share_more_two'] = int(round(self.user_profiles['is_two'].mean() * 100, 0))

    def analize_retention_and_check_hips(self):
        def analize_feature(column, title='', xlabel=''):
            
            fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(15, 10), sharex=True)
            
            # 1. Гистограмма (верхний график, индекс 0)
            column.value_counts().plot(
                kind='bar',
                ax=axes[0]
            ) 
            axes[0].set_ylabel('Количество')
            axes[0].set_xlabel(xlabel)
            axes[0].grid(True, alpha=0.3)
            
            # 2. Боксплот (нижний график, индекс 1)
            column.value_counts(normalize=True).plot(
                kind='bar',  
                ax=axes[1]
            ) 
            axes[1].set_xlabel(xlabel)
            axes[1].set_ylabel('Доля')
            axes[1].grid(True, alpha=0.3)
            
            # Автоматически подгоняем отступы между графиками
            fig.suptitle(title, fontsize=14)
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

        def analize_is_two_for_segment(column, title='', xlabel=''):

            column.value_counts(normalize=True).unstack().plot(
                kind='bar',
                figsize=(15, 6)
            )
            plt.title(title)
            plt.xlabel(xlabel)
            plt.ylabel('Доля')
            plt.grid(True, alpha=0.3)
            
            plt.show()


        analize_feature(self.user_profiles['first_order_event_type'], 'Распределение пользователей по типу первого мероприятия','Тип первого мероприятия')
        analize_feature(self.user_profiles['first_order_device'], 'Распределение пользователей по типу первого устройства ','Тип первого устройства')
        analize_feature(self.user_profiles['first_order_region'], 'Распределение пользователей по типу первого региона','Тип первого региона')

        analize_is_two_for_segment(self.user_profiles.groupby('first_order_event_type', observed=False)['is_two'], 'Распределение пользователей по типу первого мероприятия','Тип первого мероприятия')
        analize_is_two_for_segment(self.user_profiles.groupby('first_order_device', observed=False)['is_two'], 'Распределение пользователей по типу первого устройства ','Тип первого устройства')

        region_top10 = self.user_profiles.groupby('first_order_region').agg(
            total_users=('user_id', 'count')
        ).sort_values(by='total_users', ascending=False).head(10).reset_index()
        
        merged_top10_regions = region_top10.merge(self.user_profiles, how='left', on='first_order_region').groupby('first_order_region', observed=False)['is_two']

        #hip1
        analize_is_two_for_segment(self.user_profiles[self.user_profiles['first_order_event_type'].isin(['концерты','спорт'])].groupby('first_order_event_type', observed=False)['is_two'], 'Распределение пользователей по типу первого мероприятия концерты и спорт','Тип первого мероприятия')

        #hip2 
        analize_is_two_for_segment(merged_top10_regions, 'Распределение пользователей по типу первого региона','Тип первого региона')


        first_order_event_types = self.user_profiles['first_order_event_type'].value_counts(normalize=True).head(3)
        self.stats['концерты'] = int(round(first_order_event_types['концерты'] * 100, 0))
        self.stats['другое'] = int(round(first_order_event_types['другое'] * 100, 0))
        self.stats['театр'] = int(round(first_order_event_types['театр'] * 100, 0))
        
        first_order_devices = self.user_profiles['first_order_device'].value_counts(normalize=True)
        self.stats['desktop'] = int(round(first_order_devices['desktop'] * 100, 0))
        self.stats['mobile'] = int(round(first_order_devices['mobile'] * 100, 0))
        
        first_order_regions = self.user_profiles['first_order_region'].value_counts(normalize=True).head(3)
        self.stats['Каменевский регион'] = int(round(first_order_regions['Каменевский регион'] * 100, 0))
        self.stats['Североярская область'] = int(round(first_order_regions['Североярская область'] * 100, 0))
        self.stats['Широковская область'] = int(round(first_order_regions['Широковская область'] * 100, 0))

        first_order_event_type_theatre_exhibition = self.user_profiles.groupby('first_order_event_type')['is_two'].value_counts(normalize=True).unstack().sort_values(by=True, ascending=False)
        self.stats['share_theatre'] = int(round(first_order_event_type_theatre_exhibition[True]['театр'] * 100, 0))

        more_two_devices = self.user_profiles.groupby('first_order_device')['is_two'].value_counts(normalize=True).unstack().sort_values(by=True, ascending=False)
        self.stats['more_one_desktop'] = int(round(more_two_devices[True]['desktop']* 100, 0))
        self.stats['more_one_mobile'] = int(round(more_two_devices[True]['mobile']* 100, 0))

        two_regions = merged_top10_regions.value_counts(normalize=True).unstack().merge(region_top10, how='inner', on='first_order_region').set_index('first_order_region')
        self.stats['Светополянский_округ_total'] = int(round(two_regions['total_users']['Светополянский округ'], 0))
        self.stats['Каменевский_регион_total'] = int(round(two_regions['total_users']['Каменевский регион'], 0))
        self.stats['Североярская_область_total'] = int(round(two_regions['total_users']['Североярская область'], 0))

        self.stats['Светополянский_округ_share'] = int(round(two_regions[True]['Светополянский округ'] * 100, 0))
        self.stats['Каменевский_регион_share'] = int(round(two_regions[True]['Каменевский регион'] * 100, 0))
        self.stats['Североярская_область_share'] = int(round(two_regions[True]['Североярская область'] * 100, 0))

        first_order_dates = self.user_profiles.groupby(self.user_profiles['first_order_date'].dt.weekday)['is_two'].value_counts(normalize = True).unstack()[True]
        self.stats['first_order_dates_min'] = int(round(first_order_dates.min() * 100, 0))
        self.stats['first_order_dates_max'] = int(round(first_order_dates.max() * 100, 0))

        type_of_active = self.user_profiles[self.user_profiles['first_order_event_type'].isin(['концерты','спорт'])].groupby('first_order_event_type')['is_two'].value_counts(normalize=True).unstack()[True]
        self.stats['type_of_active_концерты'] = int(round(type_of_active['концерты'] * 100, 0))
        self.stats['type_of_active_спорт'] = int(round(type_of_active['спорт'] * 100, 0))
        


    def correlation_analysis(self):
        if self.orders_data is None:
            print('orders_data is empty. Please call load_data()')
            return

        corr_col= ['first_order_device',
       'first_order_region', 'first_order_event_type', 'total_orders',
       'mean_revenue_rub', 'mean_time_between_orders', 'is_two']

        interval_cols = ['total_orders', 'mean_revenue_rub', 'mean_time_between_orders']

        corr_marix = self.user_profiles[corr_col].phik_matrix(interval_cols = interval_cols)

        plt.figure(figsize=(10, 8))

        sns.heatmap(
            corr_marix,
            cmap='coolwarm',
            annot=True
        )

        plt.show()

        self.stats['corr_mean_revenue_rub'] = int(round(corr_marix['mean_revenue_rub']['total_orders'] * 100, 0))
        self.stats['corr_mean_time_between_orders'] = int(round(corr_marix['mean_time_between_orders']['total_orders'] * 100, 0))
        self.stats['corr_is_two'] = int(round(corr_marix['is_two']['total_orders'] * 100, 0))

if __name__ == '__main__':

    dataProcessor = DataProcessor()
    
    dataProcessor.load_data()
    dataProcessor.load_currency_rate()

    print(dataProcessor.orders_data.head())
    print(dataProcessor.final_tickets_tenge_df.head())
    print('elements count: ' + str(dataProcessor.orders_data.shape[0]))
    print(dataProcessor.orders_data.dtypes)
    print()
    print(dataProcessor.final_tickets_tenge_df.dtypes)
    print()

    dataProcessor.data_preprocessing()

    print('elements afeter processing count: ' + str(dataProcessor.orders_data.shape[0]))
    print(dataProcessor.orders_data.dtypes)
    print()
    print(dataProcessor.final_tickets_tenge_df.dtypes)
    print()

    dataProcessor.create_users_profile()
    print(dataProcessor.user_profiles.head())
    print()

    dataProcessor.analize_retention_and_check_hips()
    print()

    dataProcessor.correlation_analysis()
    print()
