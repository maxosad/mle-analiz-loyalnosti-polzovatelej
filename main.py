from src.processing import DataProcessor

if __name__ == '__main__':
    dataProcessor = DataProcessor()
        
    dataProcessor.load_data()
    dataProcessor.load_currency_rate()
    dataProcessor.data_preprocessing()
    dataProcessor.create_users_profile()
    dataProcessor.analize_retention_and_check_hips()
    dataProcessor.correlation_analysis()

    print(
        f'''
Выводы:
- В данных {dataProcessor.stats['cols_count']} колонок и {dataProcessor.stats['rows_count']} записей о заказах.
- Данные содержали текстовые, числовые значения и даты.

- Проанализированы пропуски - в данных пропуски только в одном столбце `days_since_prev`. Это нормально. Доля пропусков занимает {dataProcessor.stats['na_share']}%
- Были оптимизированы типы `tickets_count` до int8, `device_type_canonical`, `currency_code`, `event_type_main` - category
- В номинальных данных нет значений который относятся к пустым полям.
- Не обнаружилось явных дубликатов. Обнаружились неявные дубликаты {dataProcessor.stats['duplicates_count']}, это составляло {dataProcessor.stats['duplicates_share']}%. Их убрали из расчета.
- Выручка была приведена к единой валюте - рублям
- Основная выручка варьируется от {dataProcessor.stats['revenue_rub_25%']} до {dataProcessor.stats['revenue_rub_75%']}. Медианная выручка {dataProcessor.stats['revenue_rub_50%']}
- Основное количество билетов в заказе {dataProcessor.stats['tickets_count_25%']} - {dataProcessor.stats['tickets_count_75%']}. Медианное - {dataProcessor.stats['tickets_count_50%']}
- Исключены данные с выбросами в столбцах tickets_count и revenue_rub. Количество данных уменьшилось до {dataProcessor.stats['filtered_share']} % относительно данных без дубликатов. Всего {dataProcessor.stats['filtered_total']}

- Из данных по заказам выведены профели пользователей.
- Выведен столбец `is_two` показывающий совершил ли пользователь >=2 заказов.

- Проанализировано {dataProcessor.stats['profiles_count']} профилей пользователя
- Средняя выручку с одного заказа {dataProcessor.stats['mean_revenue_per_order']} руб
Распределение пользователей 
- {dataProcessor.stats['share_more_two']}% пользователей совершили 2 или более заказов

- {dataProcessor.stats['концерты']}% пользователей ходят на концерты 
- {dataProcessor.stats['другое']}% пользователей ходят на 'другое'
- {dataProcessor.stats['театр']}% пользователей ходят в театр

- {dataProcessor.stats['mobile']}% пользователей заказывают с мобильника
- {dataProcessor.stats['desktop']}% пользователей заказывают с пк

- {dataProcessor.stats['Каменевский регион']}% пользователей из Каменевский регион
- {dataProcessor.stats['Североярская область']}% пользователей из Североярская область 
- {dataProcessor.stats['Широковская область']}%пользователей из Широковской области 
- В остальных областях процентаж меньше

Более 1 заказа:

По типу первого заказа:

- Доля более 1 заказа выставок и театров {dataProcessor.stats['share_theatre']}%

По типу первого устройства

- Доля более 1 заказа в desktop {dataProcessor.stats['more_one_desktop']}%
- Доля более 1 заказа в mobile {dataProcessor.stats['more_one_mobile']}%

По региону первого заказа

- Светополянский округ имеет {dataProcessor.stats['Светополянский_округ_share']}% но общее количество у него {dataProcessor.stats['Светополянский_округ_total']}
- Каменевский регион имеет {dataProcessor.stats['Каменевский_регион_share']}% и общее количество {dataProcessor.stats['Каменевский_регион_total']}
- Североярская область имеет {dataProcessor.stats['Североярская_область_share']}% и общее количество {dataProcessor.stats['Североярская_область_total']}

- Тип мероприятия имеет небольшую силу на вероятность возврата на Яндекс Афишу: С концертов возвращаются {dataProcessor.stats['type_of_active_концерты']}%, а со спорта {dataProcessor.stats['type_of_active_спорт']}%

- Возвраты ранжируются от {dataProcessor.stats['first_order_dates_min']} до {dataProcessor.stats['first_order_dates_max']} %. Разница незначительная, распределение выглядит равномерным. Можем сделать вывод что день недели не влияет на возвращаемость клиентов.
- C количеством заказов сваязаны `mean_revenue_rub` `mean_time_between_orders` и `is_two` коэффициенты {dataProcessor.stats['corr_mean_revenue_rub']}, {dataProcessor.stats['corr_mean_time_between_orders']} и {dataProcessor.stats['corr_is_two']} соответственно
        '''
    )