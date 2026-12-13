using System;
using static System.Math;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class Neuron
    {
        private NeuronType type;
        private double[] weights; // weights[0] — порог (bias), далее веса входов
        private double[] inputs;

        private double output;
        private double derivative;

        // private double a = 0.01d;

        public double[] Weights { get => weights; set => weights = value; }
        public double[] Inputs { get => inputs; set => inputs = value; }
        public double Output { get => output; }
        public double Derivative { get => derivative; }

        public Neuron(double[] memoryWeights, NeuronType typeNeuron)
        {
            type = typeNeuron;
            weights = memoryWeights;
        }

        public void Activator(double[] i)
        {
            inputs = i; // передача вектора входного сигнала в массив входных данных нейрона

            double sum = weights[0]; // инициализация суммой порога 

            // Цикл вычисления индуцированного поля нейрона (линейные преобразования входных сигналов)
            for (int j = 0; j < inputs.Length; j++)
            {
                sum += inputs[j] * weights[j + 1];
            }
            switch (type)
            {
                case NeuronType.Hidden:
                    output = Logistic(sum, out derivative); // производная 
                    break;
                case NeuronType.Output:
                    double clamped = sum < -45.0 ? -45.0 : (sum > 45.0 ? 45.0 : sum);
                    output = Exp(clamped); // числитель Softmax
                    break;
            }
        }

        // Логистическая функция активации
        private double Logistic(double sum, out double deriv)
        {
            //ограничение для переполнения типа
            if (sum < -45.0) sum = -45.0;
            if (sum > 45.0) sum = 45.0;

            double y = 1.0 / (1.0 + Math.Exp(-sum));

            deriv = y * (1.0 - y); // производная

            return y;
        }
    }
}
