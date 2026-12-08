namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class HiddenLayer : Layer
    {
        // Конструктор скрытого слоя: передает параметры в базовый класс Layer
        public HiddenLayer(int non, int nopn, NeuronType nt, string type) : base(non, nopn, nt, type)
        {
        }

        // Прямой проход
        public override void Recognize(Network net, Layer nextLayer)
        {
            double[] hidden_out = new double[numofneurons]; // Вектор выходных сигналов скрытого слоя
            for (int i = 0; i < numofneurons; i++) // Сбор выходов всех нейронов слоя
            {
                hidden_out[i] = neurons[i].Output; // Запись выхода i-го нейрона
            }

            nextLayer.Data = hidden_out; // Передача массива выходов как входов для следующего слоя
        }

        // Обратное распространение ошибки 
        public override double[] BackwardPass(double[] gr_sums)
        {
            double[] gr_sum = new double[numofprevneurons]; // Градиентные суммы для предыдущего слоя
            // Вычисление градиентных сумм для передачи на предыдущий слой
            for (int j = 0; j < numofprevneurons; j++)
            {
                double sum = 0; // Накопитель взвешенного градиента для j-го входа
                for (int k = 0; k < numofneurons; k++)
                    sum += neurons[k].Weights[j + 1] * gr_sums[k] * neurons[k].Derivative; // Умножение на вес и производную сигмоиды

                gr_sum[j] = sum; // Сохранение градиента для j-го нейрона предыдущего слоя
            }

            // Коррекция синаптических весов текущего слоя (градиентный спуск с моментом)
            for (int i = 0; i < numofneurons; i++)
                for (int n = 0; n < numofprevneurons + 1; n++)
                {
                    double deltaw; // Величина изменения n-го веса i-го нейрона
                    if (n == 0) // Если n == 0, обновляем вес порога (bias, вход = 1)
                        deltaw = momentum * lastdeltaweights[i, 0] + learningrate * gr_sums[i] * neurons[i].Derivative;
                    else // Для обычных входов умножаем также на входной сигнал Inputs[n - 1]
                        deltaw = momentum * lastdeltaweights[i, n] + learningrate * gr_sums[i] * neurons[i].Inputs[n - 1] * neurons[i].Derivative;

                    lastdeltaweights[i, n] = deltaw; // Запомнить шаг изменения для следующей итерации (момент)
                    neurons[i].Weights[n] += deltaw; // Обновление веса
                }
            return gr_sum; // Возвращаем градиенты для предыдущего слоя
        }
    }
}
