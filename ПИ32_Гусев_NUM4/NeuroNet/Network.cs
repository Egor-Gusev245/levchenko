using System;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class Network
    {
        private InputLayer input_layer = null; // Входной слой (создается на время обучения или тестирования)
        private HiddenLayer hidden_layer1 = new HiddenLayer(70, 15, NeuronType.Hidden, nameof(hidden_layer1)); // 1-й скрытый слой: 70 нейронов, 15 входов
        private HiddenLayer hidden_layer2 = new HiddenLayer(32, 70, NeuronType.Hidden, nameof(hidden_layer2)); // 2-й скрытый слой: 32 нейрона, 70 входов
        private OutputLayer output_layer = new OutputLayer(10, 32, NeuronType.Output, nameof(output_layer)); // Выходной слой: 10 нейронов (цифры 0–9), 32 входа
        private double[] fact = new double[10]; // Массив фактического выхода сети (вероятности для цифр 0–9)
        private double[] e_error_avr; // Массив средней энергии ошибки по эпохам (для построения графика)
        public double[] Fact { get => fact; } // Свойство только для чтения выходных вероятностей
        public double[] E_error_avr { get => e_error_avr; set => e_error_avr = value; } // Доступ к массиву средних ошибок по эпохам

        public Network() { } // Конструктор по умолчанию

        // Прямой проход сигнала от входа к выходу
        public void ForwardPass(double[] netInput)
        {
            hidden_layer1.Data = netInput; // Подача входных 15 пикселей в 1-й скрытый слой
            hidden_layer1.Recognize(null, hidden_layer2); // Передача выходов 1-го скрытого слоя во 2-й
            hidden_layer2.Recognize(null, output_layer); // Передача выходов 2-го скрытого слоя в выходной
            output_layer.Recognize(this, null); // Вычисление Softmax и запись результата в fact
        }

        // Непосредственное обучение сети методом обратного распространения ошибки
        public void Train(Network net)
        {
            input_layer = new InputLayer(NetworkMode.Train); // Загрузка обучающей выборки из train.txt

            hidden_layer1.ResetMomentum(); // Сброс инерции 1-го скрытого слоя перед обучением
            hidden_layer2.ResetMomentum(); // Сброс инерции 2-го скрытого слоя
            output_layer.ResetMomentum(); // Сброс инерции выходного слоя

            int epoches = 8; // Количество эпох обучения
            double tmpSumError; // Энергия ошибки на одном обучающем примере
            double[] errors; // Вектор ошибок выходного слоя (ожидаемое - фактическое)
            double[] temp_gsums1; // Градиентные суммы, пришедшие от hidden_layer2 к hidden_layer1
            double[] temp_gsums2; // Градиентные суммы, пришедшие от output_layer к hidden_layer2

            e_error_avr = new double[epoches]; // Выделение массива под средние ошибки каждой эпохи
            for (int k = 0; k < epoches; k++) // Цикл по эпохам
            {
                e_error_avr[k] = 0; // Обнуление ошибки перед началом эпохи
                input_layer.Shuffling_Array_Rows(input_layer.Trainset); // Перемешивание примеров в случайном порядке
                for (int i = 0; i < input_layer.Trainset.GetLength(0); i++) // Цикл по всем обучающим примерам
                {
                    double[] tmpTrain = new double[15]; // Буфер для 15 входных пикселей текущего примера
                    for (int j = 0; j < tmpTrain.Length; j++)
                        tmpTrain[j] = input_layer.Trainset[i, j + 1]; // Копируем пиксели (столбец 0 — это метка)

                    ForwardPass(tmpTrain); // Прямой проход: получаем предсказание fact

                    tmpSumError = 0; // Обнуление энергии ошибки для текущего примера
                    errors = new double[fact.Length]; // Массив ошибок по каждому из 10 выходов
                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == input_layer.Trainset[i, 0]) // Для целевого класса эталон равен 1.0
                            errors[x] = 1.0 - fact[x];
                        else // Для всех остальных классов эталон равен 0.0
                            errors[x] = -fact[x]; // 0 - fact[x]

                        tmpSumError += errors[x] * errors[x] / 2; // Накопление квадратичной энергии ошибки
                    }
                    e_error_avr[k] += tmpSumError / errors.Length; // Суммирование средней ошибки примера в ошибку эпохи

                    // Обратный проход и корректировка весов от выхода ко входу
                    temp_gsums2 = output_layer.BackwardPass(errors); // Обновление output_layer и расчет градиентов для hidden_layer2
                    temp_gsums1 = hidden_layer2.BackwardPass(temp_gsums2); // Обновление hidden_layer2 и расчет градиентов для hidden_layer1
                    hidden_layer1.BackwardPass(temp_gsums1); // Обновление весов hidden_layer1
                }
                e_error_avr[k] /= input_layer.Trainset.GetLength(0); // Усреднение ошибки эпохи по количеству примеров
            }
            input_layer = null; // Освобождение памяти входного слоя

            string memoryDir = AppDomain.CurrentDomain.BaseDirectory + @"memory\"; // Папка сохранения обученных весов
            hidden_layer1.WeightInitialize(MemoryMode.SET, memoryDir + nameof(hidden_layer1) + "_memory.csv"); // Сохранение весов 1-го слоя
            hidden_layer2.WeightInitialize(MemoryMode.SET, memoryDir + nameof(hidden_layer2) + "_memory.csv"); // Сохранение весов 2-го слоя
            output_layer.WeightInitialize(MemoryMode.SET, memoryDir + nameof(output_layer) + "_memory.csv"); // Сохранение весов выходного слоя
        }

        // Тестирование обученной сети на тестовой выборке (без изменения весов)
        public void Test(Network net)
        {
            input_layer = new InputLayer(NetworkMode.Test); // Загрузка тестовой выборки из test.txt

            int epoches = 2; // Количество проходов тестирования
            double tmpSumError; // Энергия ошибки на одном тестовом примере
            double[] errors; // Вектор ошибок на выходе

            e_error_avr = new double[epoches]; // Массив для сохранения средней ошибки тестирования
            for (int k = 0; k < epoches; k++) // Цикл по эпохам тестирования
            {
                e_error_avr[k] = 0; // Обнуление счетчика ошибки эпохи
                //input_layer.Shuffling_Array_Rows(input_layer.Testset);
                for (int i = 0; i < input_layer.Testset.GetLength(0); i++) // Перебор всех тестовых примеров
                {
                    double[] tmpTest = new double[15]; // Буфер для 15 входных пикселей
                    for (int j = 0; j < tmpTest.Length; j++)
                        tmpTest[j] = input_layer.Testset[i, j + 1]; // Копирование пикселей (без столбца метки)

                    ForwardPass(tmpTest); // Прямой проход (веса не меняются)

                    tmpSumError = 0; // Обнуление энергии ошибки примера
                    errors = new double[fact.Length]; // Массив ошибок по 10 классам
                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == input_layer.Testset[i, 0]) // Для правильной цифры эталон 1.0
                            errors[x] = 1.0 - fact[x];
                        else // Для остальных цифр эталон 0.0
                            errors[x] = -fact[x]; // 0 - fact[x]

                        tmpSumError += errors[x] * errors[x] / 2; // Энергия ошибки по данному выходу
                    }
                    e_error_avr[k] += tmpSumError / errors.Length; // Суммирование средней ошибки примера
                }
                e_error_avr[k] /= input_layer.Testset.GetLength(0); // Средняя ошибка по всей тестовой выборке
            }
            input_layer = null; // Освобождение памяти входного слоя
        }
    }
}
