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


if __name__ == '__main__':

    dataProcessor = DataProcessor()
    
    dataProcessor.load_data()
    dataProcessor.load_currency_rate()

    print(dataProcessor.orders_data.head())
    print(dataProcessor.final_tickets_tenge_df.head())
