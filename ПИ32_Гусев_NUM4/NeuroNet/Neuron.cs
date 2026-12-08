using System;
using static System.Math;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class Neuron
    {
        private NeuronType type; // Тип нейрона (скрытый или выходной)
        private double[] weights; // Массив весов (weights[0] — порог/смещение bias, остальные — веса входов)
        private double[] inputs; // Массив входных сигналов, пришедших на нейрон

        private double output; // Выходное значение нейрона после функции активации
        private double derivative; // Значение производной функции активации (для обратного распространения)

        // private double a = 0.01d; // Закомментированный параметр наклона (например, для Leaky ReLU)

        public double[] Weights { get => weights; set => weights = value; } // Доступ к массиву весов
        public double[] Inputs { get => inputs; set => inputs = value; } // Доступ к массиву входов
        public double Output { get => output; } // Только чтение выходного значения
        public double Derivative { get => derivative; } // Только чтение производной

        // Конструктор нейрона: задает начальные веса и тип нейрона
        public Neuron(double[] memoryWeights, NeuronType typeNeuron)
        {
            type = typeNeuron; // Сохранение типа нейрона
            weights = memoryWeights; // Присвоение вектора весов
        }

        // Вычисление взвешенной суммы и применение функции активации
        public void Activator(double[] i)
        {
            inputs = i; // передача вектора входного сигнала в массив входных данных нейрона

            double sum = weights[0]; // Инициализация суммы весом порога (bias, условно вход равен 1)

            // Цикл вычисления индуцированного поля нейрона (линейные преобразования входных сигналов)
            for (int j = 0; j < inputs.Length; j++)
            {
                sum += inputs[j] * weights[j + 1]; // Прибавление произведения входа на соответствующий вес
            }
            switch (type)
            {
                case NeuronType.Hidden: // Для скрытого слоя — сигмоида (логистическая функция)
                    output = Logistic(sum); // Вычисление выхода нейрона
                    derivative = output * (1.0 - output); // Производная сигмоиды: f'(x) = f(x) * (1 - f(x))
                    break;
                case NeuronType.Output: // Для выходного слоя — числитель Softmax (экспонента)
                    double clamped = sum < -45.0 ? -45.0 : (sum > 45.0 ? 45.0 : sum); // Ограничение суммы во избежание переполнения Exp
                    output = Exp(clamped); // Вычисление e^sum (нормировка на сумму происходит в OutputLayer)
                    break;
            }
        }

        // Логистическая функция активации (сигмоида)
        private double Logistic(double sum)
        {
            // Ограничиваем sum для защиты от переполнения double при вычислении Exp(-sum)
            if (sum < -45.0) return 0.0; // При очень малом аргументе сигмоида стремится к 0
            if (sum > 45.0) return 1.0; // При очень большом аргументе сигмоида стремится к 1

            return 1.0 / (1.0 + Math.Exp(-sum)); // Классическая формула сигмоиды: 1 / (1 + e^(-x))
        }
    }
}
