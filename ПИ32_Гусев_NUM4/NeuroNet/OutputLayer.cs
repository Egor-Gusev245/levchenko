using System.Reflection;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class OutputLayer : Layer
    {
        // Конструктор выходного слоя: передает параметры в базовый класс Layer
        public OutputLayer(int non, int nopn, NeuronType nt, string type) : base(non, nopn, nt, type)
        {
        }

        // Прямой проход: завершение вычисления Softmax и запись вероятностей в net.Fact
        public override void Recognize(Network net, Layer nextLayer)
        {
            double e_sum = 0; // Сумма экспонент всех выходных нейронов (знаменатель Softmax)
            for (int i = 0; i < neurons.Length; i++)
                e_sum += neurons[i].Output; // Суммируем e^(sum_i), вычисленные в Neuron.Activator

            for (int i = 0; i < neurons.Length; i++)
                net.Fact[i] = neurons[i].Output / e_sum; // Нормировка: получаем распределение вероятностей (сумма = 1)
        }

        // Обратное распространение ошибки от выходного слоя к последнему скрытому слою
        public override double[] BackwardPass(double[] errors)
        {
            double[] gr_sum = new double[numofprevneurons]; // Градиентные суммы для предыдущего скрытого слоя

            // Вычисление градиентных сумм, передаваемых на предыдущий слой
            for (int j = 0; j < numofprevneurons; j++)
            {
                double sum = 0; // Сумма произведений весов на ошибки выходных нейронов
                for (int k = 0; k < numofneurons; k++)
                    sum += neurons[k].Weights[j + 1] * errors[k]; // Для Softmax + Cross-Entropy локальный градиент равен error[k]

                gr_sum[j] = sum; // Запись градиента для j-го нейрона предыдущего слоя
            }

            // Коррекция весов выходного слоя (градиентный спуск с моментом)
            for (int i = 0; i < numofneurons; i++)
                for (int n = 0; n < numofprevneurons + 1; n++)
                {
                    double deltaw; // Шаг изменения n-го веса i-го нейрона
                    if (n == 0) // Пороговый вес (bias, вход = 1)
                        deltaw = momentum * lastdeltaweights[i, 0] + learningrate * errors[i];
                    else // Синаптический вес связи со входом Inputs[n - 1]
                        deltaw = momentum * lastdeltaweights[i, n] + learningrate * errors[i] * neurons[i].Inputs[n - 1];

                    lastdeltaweights[i, n] = deltaw; // Сохранение шага для инерции (момента)
                    neurons[i].Weights[n] += deltaw; // Обновление веса
                }
            return gr_sum; // Возвращаем градиенты для предыдущего слоя
        }
    }
}
