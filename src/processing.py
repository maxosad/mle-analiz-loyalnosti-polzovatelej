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
        self.orders_data = self.orders_data.drop_duplicates(subset_col, keep='first')

        quant99 = self.orders_data['revenue_rub'].quantile(0.99)
        self.orders_data = self.orders_data[self.orders_data['revenue_rub'] < quant99]
        self.orders_data = self.orders_data[self.orders_data['revenue_rub'] > 0]

        ti_quant99 = self.orders_data['tickets_count'].quantile(0.99)
        self.orders_data = self.orders_data[self.orders_data['tickets_count'] < ti_quant99]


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
