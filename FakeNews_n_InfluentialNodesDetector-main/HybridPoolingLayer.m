classdef HybridPoolingLayer < nnet.layer.Layer
    % HybridPoolingLayer
    % Implements Eq. (8): S = p * S_avg + (1 - p) * S_max in the paper
    
    properties
        PoolSize
        Stride
        Padding
    end

    properties (Learnable)
        % The teachable parameter 'p'
        MixingParameter
    end

    methods
        function layer = HybridPoolingLayer(name, poolSize, stride)
            % Constructor
            layer.Name = name;
            layer.Description = "Hybrid Pooling (Max + Avg) with learnable p";

            layer.PoolSize = poolSize;
            layer.Stride = stride;
            layer.Padding = 'same';

            % Initialize p to 0.5 (equal weight)
            layer.MixingParameter = dlarray(0.5); 
        end

        function Z = predict(layer, X)

            % 1. Average Pooling
            S_avg = avgpool(X, layer.PoolSize, ...
                'Stride', layer.Stride, ...
                'Padding', layer.Padding, ...
                'DataFormat', 'SSCB'); 

            % 2. Max Pooling
            S_max = maxpool(X, layer.PoolSize, ...
                'Stride', layer.Stride, ...
                'Padding', layer.Padding, ...
                'DataFormat', 'SSCB');

            % 3. Combine
            p = layer.MixingParameter;
            Z = (p .* S_avg) + ((1 - p) .* S_max);
        end
    end
end